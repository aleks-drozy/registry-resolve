"""Precision/recall/PR-curve/threshold-selection harness against human labels.

With an empty ``gold_standard/labels.csv`` (the state this repo ships in —
see DO-NOT rules in the plan) this exits cleanly reporting "0 labels found",
rather than crashing or fabricating a number. No precision, recall, F1, or
threshold is ever printed as a real result until real labels exist; every
number this module reports is qualified by the sample size it came from and
should be treated as provisional until Alex has actually labelled the
sample.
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
