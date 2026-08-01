"""Precision/recall/PR-curve/threshold-selection harness against human labels.

With an empty ``gold_standard/labels.csv`` (the state this repo ships in —
see DO-NOT rules in the plan) this exits cleanly reporting "0 labels found",
rather than crashing or fabricating a number. No precision, recall, F1, or
threshold is ever printed as a real result until real labels exist; every
number this module reports is qualified by the sample size it came from and
should be treated as provisional until Alex has actually labelled the
sample.

Also reports intra-rater reliability (Cohen's kappa) over the planted
reliability-duplicate pairs from ``gold/sample.py``'s
``add_reliability_duplicates`` — the mechanism the labelling guidelines
promise but that nothing previously computed. This is deliberately NOT a
re-judgement of any individual pair (that would defeat blind labelling and
break the project's no-LLM-bootstrapped-labels rule); it only checks
whether the same human labelled the same pair the same way twice.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

LABELS_COLUMNS = [
    "pair_id",
    "label",
    "confidence",
    "note",
    "labeller",
    "labelled_at",
    "seconds_spent",
]

VALID_LABELS = {"match", "non_match", "unsure"}


def load_labels(labels_csv_path) -> pd.DataFrame:
    """Load labels.csv. Returns an empty (header-only) frame if the file is
    missing or genuinely has zero label rows -- this is the expected state
    before Alex has labelled anything, not an error condition.
    """
    path = Path(labels_csv_path)
    if not path.exists():
        return pd.DataFrame(columns=LABELS_COLUMNS)
    df = pd.read_csv(path, dtype=str)
    for col in LABELS_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    return df[LABELS_COLUMNS]


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (better than normal
    approximation at small n, which is exactly our situation with n~300).
    """
    if n == 0:
        return (float("nan"), float("nan"))
    p_hat = successes / n
    denom = 1 + z**2 / n
    centre = p_hat + z**2 / (2 * n)
    margin = z * math.sqrt((p_hat * (1 - p_hat) + z**2 / (4 * n)) / n)
    low = (centre - margin) / denom
    high = (centre + margin) / denom
    return (max(0.0, low), min(1.0, high))


def compute_precision_recall_at_threshold(
    labels_df: pd.DataFrame,
    scores_df: pd.DataFrame,
    threshold: float,
    score_col: str = "match_probability",
) -> dict:
    """Precision/recall at one threshold, on labelled pairs only.

    ``unsure`` labels are excluded from the computation but their count is
    always reported alongside -- never silently dropped, per the plan.
    Uses the stratum sample_weight column (if present in scores_df) to
    reweight precision/recall back to the candidate population; falls back
    to an unweighted (raw sample) estimate if weights are absent.
    """
    merged = labels_df.merge(scores_df, on="pair_id", how="inner")
    decided = merged[merged["label"].isin(["match", "non_match"])].copy()
    n_unsure = (merged["label"] == "unsure").sum()

    if len(decided) == 0:
        return {
            "threshold": threshold,
            "n_labelled": len(labels_df),
            "n_decided": 0,
            "n_unsure": int(n_unsure),
            "precision": float("nan"),
            "recall": float("nan"),
            "precision_ci": (float("nan"), float("nan")),
            "recall_ci": (float("nan"), float("nan")),
        }

    weights = (
        decided["sample_weight"] if "sample_weight" in decided.columns else pd.Series(1.0, index=decided.index)
    )
    predicted_match = decided[score_col] >= threshold
    actual_match = decided["label"] == "match"

    tp = (weights * (predicted_match & actual_match)).sum()
    fp = (weights * (predicted_match & ~actual_match)).sum()
    fn = (weights * (~predicted_match & actual_match)).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")

    tp_unweighted = int((predicted_match & actual_match).sum())
    fp_unweighted = int((predicted_match & ~actual_match).sum())
    fn_unweighted = int((~predicted_match & actual_match).sum())

    precision_ci = wilson_ci(tp_unweighted, tp_unweighted + fp_unweighted)
    recall_ci = wilson_ci(tp_unweighted, tp_unweighted + fn_unweighted)

    return {
        "threshold": threshold,
        "n_labelled": len(labels_df),
        "n_decided": len(decided),
        "n_unsure": int(n_unsure),
        "precision": precision,
        "recall": recall,
        "precision_ci": precision_ci,
        "recall_ci": recall_ci,
    }


def pr_curve(
    labels_df: pd.DataFrame,
    scores_df: pd.DataFrame,
    thresholds: list[float] | None = None,
    score_col: str = "match_probability",
) -> pd.DataFrame:
    thresholds = thresholds or [round(t, 2) for t in [i / 20 for i in range(21)]]
    rows = [
        compute_precision_recall_at_threshold(labels_df, scores_df, t, score_col)
        for t in thresholds
    ]
    return pd.DataFrame(rows)


def reliability_duplicate_pairs(labels_df: pd.DataFrame, scores_df: pd.DataFrame) -> pd.DataFrame:
    """Join each reliability-duplicate's label back to its original's label.

    ``scores_df`` must carry ``reliability_duplicate_of`` (written by
    ``gold/sample.py``'s ``add_reliability_duplicates`` via
    ``build_scores_view`` — never present in the labeller-facing view).
    Returns one row per planted pair where BOTH halves were actually
    labelled; a duplicate that's still sitting unlabelled in the queue is
    silently excluded here (not an error — just not yet usable for the
    reliability estimate).
    """
    columns = ["original_pair_id", "duplicate_pair_id", "original_label", "duplicate_label"]
    if "reliability_duplicate_of" not in scores_df.columns:
        return pd.DataFrame(columns=columns)

    dup_map = scores_df.loc[
        scores_df["reliability_duplicate_of"].notna(), ["pair_id", "reliability_duplicate_of"]
    ]
    label_lookup = labels_df.set_index("pair_id")["label"]

    rows = []
    for _, row in dup_map.iterrows():
        dup_id, orig_id = row["pair_id"], row["reliability_duplicate_of"]
        if dup_id in label_lookup.index and orig_id in label_lookup.index:
            rows.append(
                {
                    "original_pair_id": orig_id,
                    "duplicate_pair_id": dup_id,
                    "original_label": label_lookup[orig_id],
                    "duplicate_label": label_lookup[dup_id],
                }
            )
    return pd.DataFrame(rows, columns=columns)


def cohens_kappa(
    pairs_df: pd.DataFrame, categories: tuple[str, ...] = ("match", "non_match", "unsure")
) -> dict:
    """Two-rater Cohen's kappa where both raters are the same person, one
    judgement made blind and later than the other, on the same pair under a
    different pair_id. Computed by hand (no sklearn dependency, matching
    this project's pinned stack — see pyproject.toml).

    ``po`` is raw observed agreement; ``pe`` is the agreement expected by
    chance given each label's marginal frequency; kappa is the standard
    ``(po - pe) / (1 - pe)``. Returns NaN fields (not a crash) when there
    are zero usable pairs.
    """
    n = len(pairs_df)
    if n == 0:
        return {"n_pairs": 0, "po": float("nan"), "pe": float("nan"), "kappa": float("nan")}

    agree = pairs_df["original_label"] == pairs_df["duplicate_label"]
    po = agree.mean()

    p_orig = pairs_df["original_label"].value_counts(normalize=True).reindex(categories, fill_value=0)
    p_dup = pairs_df["duplicate_label"].value_counts(normalize=True).reindex(categories, fill_value=0)
    pe = sum(p_orig[c] * p_dup[c] for c in categories)

    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    return {"n_pairs": n, "po": po, "pe": pe, "kappa": kappa}


# Alex's bar, not Landis & Koch's (1977) academic convention -- this gold
# standard is meant to back real claims on GitHub/LinkedIn/CV, so the pass
# bar is deliberately tighter than the textbook "substantial agreement"
# cutoff of 0.61. A number that only clears an academic convention isn't
# good enough to put next to your name; a number that clears THIS bar is.
KAPPA_BANDS: list[tuple[float, str]] = [
    (0.80, "trustworthy"),
    (0.60, "borderline -- re-check disagreements before citing this"),
    (float("-inf"), "not trustworthy -- do not cite precision/recall from this sample yet"),
]


def describe_kappa(kappa: float) -> str:
    if kappa != kappa:  # NaN
        return "undefined (no usable reliability pairs)"
    for lower, label in KAPPA_BANDS:
        if kappa >= lower:
            return label
    return "not trustworthy -- do not cite precision/recall from this sample yet"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--labels",
        default="gold_standard/labels.csv",
        help="Path to labels.csv (append-only output of gold/label_app.py)",
    )
    parser.add_argument(
        "--scores",
        default="gold_standard/candidate_scores.parquet",
        help="Path to the scores parquet written by gold/sample.py",
    )
    args = parser.parse_args(argv)

    labels_df = load_labels(args.labels)
    if len(labels_df) == 0:
        print(f"0 labels found in {args.labels}. Nothing to evaluate yet.")
        print(
            "Run gold/label_app.py (or fill in labels_template.csv and convert it "
            "to labels.csv) to start collecting real labels before running this again."
        )
        return 0

    scores_path = Path(args.scores)
    if not scores_path.exists():
        print(f"Labels found ({len(labels_df)} rows) but scores file {args.scores} is missing.")
        print("Cannot compute precision/recall without the candidate scores.")
        return 1

    scores_df = pd.read_parquet(scores_path)
    curve = pr_curve(labels_df, scores_df)
    n_decided = curve.iloc[0]["n_decided"] if len(curve) else 0
    n_unsure = curve.iloc[0]["n_unsure"] if len(curve) else 0
    print(f"{len(labels_df)} labels loaded ({n_decided} decided, {n_unsure} unsure, excluded from P/R).")
    if n_decided < 300:
        print(
            f"NOTE: n={n_decided} decided labels gives roughly +/-5-6pp Wilson CI width at "
            "typical precision/recall values -- under-claim precision, do not round up."
        )
    print(curve.to_string(index=False))

    print()
    dup_pairs = reliability_duplicate_pairs(labels_df, scores_df)
    kappa_stats = cohens_kappa(dup_pairs)
    if kappa_stats["n_pairs"] == 0:
        print("Reliability check: no usable planted duplicate pairs found (older sample, or none labelled yet).")
    else:
        n_agree = int(round(kappa_stats["po"] * kappa_stats["n_pairs"]))
        print(
            f"Reliability check ({kappa_stats['n_pairs']} planted re-ask pairs): "
            f"{n_agree}/{kappa_stats['n_pairs']} agree ({kappa_stats['po']:.1%}), "
            f"Cohen's kappa={kappa_stats['kappa']:.3f} ({describe_kappa(kappa_stats['kappa'])})."
        )
        disagreements = dup_pairs[dup_pairs["original_label"] != dup_pairs["duplicate_label"]]
        if len(disagreements):
            print("Disagreements (original vs re-asked label) -- worth a manual look:")
            print(disagreements.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
