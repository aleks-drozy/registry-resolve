"""Stratified sampling of ~300 candidate pairs for human gold-standard labelling.

Sampling frame: the union-blocked candidate pool (B6), scored by the
provisional, uncalibrated Splink model. Strata (per the plan):

  A: top decile of match weight                    n=60
  B: uncertainty band, match_probability 0.3-0.8    n=100
  C: blocked but low-scoring, 0.05-0.3              n=60
  D: adversarial/edge cases (targeted rules)         n=60
  E: uniform random from the whole candidate pool    n=20

Every sampled pair carries its stratum and a sampling weight, so precision/
recall computed later can be reweighted back to the candidate population
instead of being quoted off a deliberately hard sample — stratum E is what
anchors the base rate.

Blind labelling requirement: this module writes the labeller-facing file
WITHOUT the model score. Scores are written to a SEPARATE file joined only
on ``pair_id``, so the labelling UI (gold/label_app.py) never has access to
them. That separation is enforced here, not left to label_app.py's
discipline, because that is the only way "the labeller never sees the
score" is actually guaranteed rather than merely intended.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import pandas as pd

STRATA = ["A", "B", "C", "D", "E"]

DEFAULT_STRATUM_SIZES = {"A": 60, "B": 100, "C": 60, "D": 60, "E": 20}

LABELLER_FACING_COLUMNS = [
    "pair_id",
    "left_source",
    "left_id",
    "left_name_raw",
    "left_name_norm",
    "left_legal_form",
    "left_address",
    "right_source",
    "right_id",
    "right_name_raw",
    "right_name_norm",
    "right_legal_form",
    "right_address",
]


# --- stratum D adversarial rule detectors ------------------------------------
# Each returns a boolean Series over a candidate-pairs DataFrame. These are
# detection heuristics for SAMPLING PURPOSES ONLY -- they decide which pairs
# are *offered* to the labeller as hard cases; they never decide or suggest
# the label itself.


def _same_name_diff_county(df: pd.DataFrame) -> pd.Series:
    return (df["left_name_core"] == df["right_name_core"]) & (
        df["left_county"].notna()
        & df["right_county"].notna()
        & (df["left_county"] != df["right_county"])
    )


def _legal_form_only_difference(df: pd.DataFrame) -> pd.Series:
    return (df["left_name_core"] == df["right_name_core"]) & (
        df["left_legal_form"] != df["right_legal_form"]
    )


def _trading_as_pair(df: pd.DataFrame) -> pd.Series:
    return df.get("left_trading_name_variant", pd.Series(False, index=df.index)).notna() | df.get(
        "right_trading_name_variant", pd.Series(False, index=df.index)
    ).notna()


_GENERIC_TOKENS = {"SERVICES", "IRELAND", "GROUP", "LIMITED", "HOLDINGS", "SOLUTIONS"}


def _generic_name(df: pd.DataFrame) -> pd.Series:
    def is_generic(name_core: str) -> bool:
        tokens = set(str(name_core).split())
        return len(tokens & _GENERIC_TOKENS) >= 2

    return df["left_name_core"].apply(is_generic) | df["right_name_core"].apply(is_generic)


def _parent_sibling_lookalike(df: pd.DataFrame) -> pd.Series:
    # "X HOLDINGS" vs "X OPERATIONS" vs "X (IRELAND)" -- same leading token(s),
    # differing trailing qualifier.
    def first_two(name: str) -> str:
        parts = str(name).split()
        return " ".join(parts[:2])

    left_prefix = df["left_name_core"].apply(first_two)
    right_prefix = df["right_name_core"].apply(first_two)
    return (left_prefix == right_prefix) & (df["left_name_core"] != df["right_name_core"])


def _temporal_conflict(df: pd.DataFrame) -> pd.Series:
    if not {"award_date", "company_reg_date"}.issubset(df.columns):
        return pd.Series(False, index=df.index)
    award = pd.to_datetime(df["award_date"], errors="coerce")
    reg = pd.to_datetime(df["company_reg_date"], errors="coerce")
    dissolved = pd.to_datetime(df.get("comp_dissolved_date"), errors="coerce")
    predates_incorporation = award.notna() & reg.notna() & (award < reg)
    postdates_dissolution = award.notna() & dissolved.notna() & (award > dissolved)
    return predates_incorporation | postdates_dissolution


STRATUM_D_RULES = {
    "same_name_diff_county": _same_name_diff_county,
    "legal_form_only_difference": _legal_form_only_difference,
    "trading_as_pair": _trading_as_pair,
    "generic_name": _generic_name,
    "parent_sibling_lookalike": _parent_sibling_lookalike,
    "temporal_conflict": _temporal_conflict,
}


def flag_stratum_d_candidates(df: pd.DataFrame) -> pd.DataFrame:
    """Add one boolean column per Stratum-D rule plus `is_stratum_d_eligible`."""
    out = df.copy()
    any_hit = pd.Series(False, index=out.index)
    for rule_name, rule_fn in STRATUM_D_RULES.items():
        col = f"adversarial_{rule_name}"
        try:
            hits = rule_fn(out)
        except KeyError:
            hits = pd.Series(False, index=out.index)
        out[col] = hits
        any_hit = any_hit | hits
    out["is_stratum_d_eligible"] = any_hit
    return out


def stratified_sample(
    candidates_df: pd.DataFrame,
    score_col: str = "match_probability",
    stratum_sizes: dict[str, int] | None = None,
    seed: int = 20260730,
) -> pd.DataFrame:
    """Draw the stratified sample of candidate pairs, per the plan's five strata.

    ``candidates_df`` is the full union-blocked, scored candidate pool. It
    must already have ``left_name_core`` / ``right_name_core`` /
    ``left_legal_form`` / ``right_legal_form`` columns (and, where
    applicable, county/trading-name/date columns) for stratum-D rule
    detection.

    Raises ValueError rather than silently under-sampling if the candidate
    pool is too small for a requested stratum size -- silently returning
    fewer rows than asked for is exactly the kind of thing that should be
    surfaced, not hidden.
    """
    sizes = stratum_sizes or DEFAULT_STRATUM_SIZES
    df = flag_stratum_d_candidates(candidates_df)
    df = df.reset_index(drop=True)
    df["_row_id"] = df.index

    rng_seed = seed
    picked_indices: set[int] = set()
    strata_frames = []

    def _sample(pool: pd.DataFrame, n: int, stratum: str, offset: int) -> pd.DataFrame:
        available = pool[~pool["_row_id"].isin(picked_indices)]
        if len(available) < n:
            raise ValueError(
                f"Stratum {stratum} requested {n} pairs but only "
                f"{len(available)} eligible candidates remain in the pool "
                f"after excluding pairs already assigned to other strata."
            )
        chosen = available.sample(n=n, random_state=rng_seed + offset)
        picked_indices.update(chosen["_row_id"])
        chosen = chosen.copy()
        chosen["stratum"] = stratum
        return chosen

    sorted_by_score = df.sort_values(score_col, ascending=False)
    top_decile_cutoff = max(1, int(len(df) * 0.10))
    stratum_a_pool = sorted_by_score.iloc[:top_decile_cutoff]
    strata_frames.append(_sample(stratum_a_pool, sizes["A"], "A", offset=1))

    stratum_b_pool = df[(df[score_col] >= 0.3) & (df[score_col] <= 0.8)]
    strata_frames.append(_sample(stratum_b_pool, sizes["B"], "B", offset=2))

    stratum_c_pool = df[(df[score_col] >= 0.05) & (df[score_col] < 0.3)]
    strata_frames.append(_sample(stratum_c_pool, sizes["C"], "C", offset=3))

    stratum_d_pool = df[df["is_stratum_d_eligible"]]
    strata_frames.append(_sample(stratum_d_pool, sizes["D"], "D", offset=4))

    stratum_e_pool = df
    strata_frames.append(_sample(stratum_e_pool, sizes["E"], "E", offset=5))

    sampled = pd.concat(strata_frames, ignore_index=True)

    stratum_pool_sizes = {
        "A": len(stratum_a_pool),
        "B": len(stratum_b_pool),
        "C": len(stratum_c_pool),
        "D": len(stratum_d_pool),
        "E": len(stratum_e_pool),
    }
    sampled["sample_weight"] = sampled["stratum"].map(
        lambda s: stratum_pool_sizes[s] / sizes[s]
    )
    return sampled.drop(columns=["_row_id"])


def _opaque_dup_pair_id(original_pair_id: str, seed: int, taken: set[str]) -> str:
    """Derive a new id in the same ``pair_NNNN`` namespace, indistinguishable

    from an ordinary pair id -- no ``-dup`` suffix or other recognisable
    marker. Salted-hash derived, with a nonce bump on collision against
    ``taken`` (ids already assigned within this sample).
    """
    nonce = 0
    while True:
        digest = hashlib.sha256(f"{original_pair_id}:{seed}:{nonce}".encode("utf-8")).hexdigest()
        candidate = f"pair_{int(digest[:8], 16) % 10000:04d}"
        if candidate not in taken:
            return candidate
        nonce += 1


def add_reliability_duplicates(
    sampled_df: pd.DataFrame, frac: float = 0.10, seed: int = 20260730
) -> pd.DataFrame:
    """Plant a reseeded duplicate re-ask for a fraction of pairs (Cohen's kappa check).

    Duplicate rows get a NEW, opaque pair_id in the same ``pair_NNNN``
    namespace as ordinary pairs (so the labeller cannot recognise them by ID
    -- no ``-dup`` suffix or other visible marker) but carry
    ``reliability_duplicate_of`` pointing back to the original pair_id, and
    are shuffled into the queue rather than appended at the end. That
    back-pointer must only ever reach the scores file
    (``build_scores_view``), never the labeller-facing view.
    """
    n = max(1, int(round(len(sampled_df) * frac)))
    dupes = sampled_df.sample(n=n, random_state=seed).copy()
    dupes["reliability_duplicate_of"] = dupes["pair_id"]

    taken = set(sampled_df["pair_id"])
    new_ids = []
    for original_pid in dupes["pair_id"]:
        new_id = _opaque_dup_pair_id(original_pid, seed, taken)
        taken.add(new_id)
        new_ids.append(new_id)
    dupes["pair_id"] = new_ids

    sampled_df = sampled_df.copy()
    sampled_df["reliability_duplicate_of"] = None

    combined = pd.concat([sampled_df, dupes], ignore_index=True)
    shuffled = combined.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return shuffled


def assign_pair_ids(sampled_df: pd.DataFrame) -> pd.DataFrame:
    out = sampled_df.copy()
    out["pair_id"] = [f"pair_{i:04d}" for i in range(len(out))]
    return out


# --- blind split: labeller view vs score view -------------------------------


def build_labeller_facing_view(sampled_df: pd.DataFrame) -> pd.DataFrame:
    """The ONLY file the labelling UI/CSV is allowed to read from.

    Contains no match_probability, match_weight, or any score-derived
    column, and is NOT ordered by score (callers should shuffle before
    writing, e.g. via add_reliability_duplicates, which already shuffles).
    """
    cols = [c for c in LABELLER_FACING_COLUMNS if c in sampled_df.columns]
    missing = [c for c in LABELLER_FACING_COLUMNS if c not in sampled_df.columns]
    view = sampled_df[cols].copy()
    for c in missing:
        view[c] = pd.NA
    return view[LABELLER_FACING_COLUMNS]


def build_scores_view(
    sampled_df: pd.DataFrame, score_cols: list[str] | None = None
) -> pd.DataFrame:
    """The scores file — joined back to labels on pair_id only AFTER labelling.

    Also carries ``reliability_duplicate_of`` when present, so the kappa
    computation can still map a reliability-duplicate pair_id back to its
    original -- that back-pointer must never appear in the labeller-facing
    view, only here.
    """
    score_cols = score_cols or ["match_probability", "match_weight"]
    cols = ["pair_id", "stratum", "sample_weight"]
    if "reliability_duplicate_of" in sampled_df.columns:
        cols.append("reliability_duplicate_of")
    cols += [c for c in score_cols if c in sampled_df.columns]
    return sampled_df[cols].copy()


def write_label_artifacts(sampled_df: pd.DataFrame, out_dir) -> dict[str, str]:
    """Write the labeller-facing parquet/CSV and the separate scores parquet.

    Returns the dict of paths written. ``out_dir`` may be a str or Path.
    """
    from pathlib import Path

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    labeller_view = build_labeller_facing_view(sampled_df)
    scores_view = build_scores_view(sampled_df)

    candidates_parquet = out_dir / "candidates_to_label.parquet"
    scores_parquet = out_dir / "candidate_scores.parquet"
    template_csv = out_dir / "labels_template.csv"

    labeller_view.to_parquet(candidates_parquet, index=False)
    scores_view.to_parquet(scores_parquet, index=False)

    template = labeller_view.copy()
    template["label"] = ""  # TODO for the labeller: match / non_match / unsure
    template["confidence"] = ""  # TODO: 1-3
    template["note"] = ""
    template.to_csv(template_csv, index=False, encoding="utf-8")

    return {
        "candidates_parquet": str(candidates_parquet),
        "scores_parquet": str(scores_parquet),
        "labels_template_csv": str(template_csv),
    }
