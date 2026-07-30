"""Deterministic linking passes — run before any probabilistic step.

Tier 0: true ID join, charities."CRO Number" -> cro.company_num. This is the
free labelled-truth-set-at-scale the plan leans on for blocking-recall
measurement later.

Tier 1: deterministic exact-name join, accepted only when unique on both
sides after normalisation. Ambiguous exact-name collisions are NOT
auto-accepted — they fall through to the Splink residual pass.

Everything here operates on already-normalised DataFrames (see
normalise.names / normalise.addresses) — this module does not normalise.
"""

from __future__ import annotations

import pandas as pd

LINK_METHOD_DET_ID = "det_id"
LINK_METHOD_DET_EXACT = "det_exact"


def tier0_id_join(
    charities_df: pd.DataFrame,
    cro_df: pd.DataFrame,
    charity_cro_number_col: str = "cro_number_norm",
    cro_company_num_col: str = "company_num",
    charity_id_col: str = "Registered Charity Number",
    cro_id_col: str = "company_num",
) -> pd.DataFrame:
    """Join charities to CRO companies on the CRO Number ID field.

    ``charity_cro_number_col`` must already be a cleaned, nullable-integer
    column (see ingest.charities.normalise_cro_number). Charities with a
    null CRO number are excluded up front — they cannot participate in
    Tier 0 by definition, and that exclusion is exactly what
    ``tier0_coverage_report`` is for.

    Returns one row per successfully joined pair with
    ``link_method='det_id'`` and an infinite/exact match weight sentinel.
    """
    charities_with_id = charities_df[charities_df[charity_cro_number_col].notna()].copy()
    cro_keyed = cro_df.copy()
    cro_keyed[cro_company_num_col] = pd.to_numeric(
        cro_keyed[cro_company_num_col], errors="coerce"
    ).astype("Int64")

    merged = charities_with_id.merge(
        cro_keyed,
        left_on=charity_cro_number_col,
        right_on=cro_company_num_col,
        how="inner",
        suffixes=("_charity", "_cro"),
    )
    merged["link_method"] = LINK_METHOD_DET_ID
    merged["match_weight"] = float("inf")
    merged["match_probability"] = 1.0
    return merged


def tier0_coverage_report(
    charities_df: pd.DataFrame,
    tier0_result_df: pd.DataFrame,
    charity_id_col: str = "Registered Charity Number",
    governing_form_col: str = "Governing Form",
) -> pd.DataFrame:
    """Computed (never guessed) Tier-0 coverage %, overall and split by governing form.

    A charity counts as "linked" if its charity_id_col value appears in
    tier0_result_df's charity_id_col (post-merge, suffixed as
    ``{charity_id_col}_charity`` if the column name collides with the CRO
    frame's own columns — handled defensively below).
    """
    id_col_in_result = charity_id_col
    if id_col_in_result not in tier0_result_df.columns:
        id_col_in_result = f"{charity_id_col}_charity"

    linked_ids = set(tier0_result_df[id_col_in_result]) if len(tier0_result_df) else set()

    grouped = (
        charities_df.groupby(governing_form_col, dropna=False)[charity_id_col]
        .apply(lambda s: pd.Series({"total": len(s), "linked": s.isin(linked_ids).sum()}))
        .unstack()
    )
    grouped["coverage_pct"] = (grouped["linked"] / grouped["total"] * 100).round(2)
    grouped = grouped.reset_index().rename(columns={governing_form_col: "governing_form"})

    overall_total = len(charities_df)
    overall_linked = charities_df[charity_id_col].isin(linked_ids).sum()
    overall = pd.DataFrame(
        [
            {
                "governing_form": "__ALL__",
                "total": overall_total,
                "linked": overall_linked,
                "coverage_pct": round(overall_linked / overall_total * 100, 2)
                if overall_total
                else 0.0,
            }
        ]
    )
    return pd.concat([overall, grouped], ignore_index=True)


def tier1_exact_name_join(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    left_name_col: str = "name_norm",
    right_name_col: str = "name_norm",
    left_id_col: str = "left_id",
    right_id_col: str = "right_id",
) -> dict[str, pd.DataFrame]:
    """Deterministic exact-name join, 1:1-only.

    A normalised name that is unique on BOTH sides is auto-accepted as a
    match (``link_method='det_exact'``). A normalised name that appears more
    than once on either side is ambiguous and is NOT auto-linked — every row
    sharing that name on both sides is returned in ``ambiguous`` instead, to
    be resolved by the Splink residual pass.

    Returns {"matched": df, "ambiguous": df}.
    """
    left_counts = left_df[left_name_col].value_counts()
    right_counts = right_df[right_name_col].value_counts()

    left_unique_names = set(left_counts[left_counts == 1].index)
    right_unique_names = set(right_counts[right_counts == 1].index)
    unique_both = left_unique_names & right_unique_names

    left_u = left_df[left_df[left_name_col].isin(unique_both)]
    right_u = right_df[right_df[right_name_col].isin(unique_both)]

    matched = left_u.merge(
        right_u,
        left_on=left_name_col,
        right_on=right_name_col,
        how="inner",
        suffixes=("_left", "_right"),
    )
    matched["link_method"] = LINK_METHOD_DET_EXACT

    ambiguous_names = (set(left_counts.index) | set(right_counts.index)) - unique_both
    # Only names present on both sides but ambiguous on at least one are
    # genuinely "collisions" worth flagging; names present on only one side
    # simply have no exact counterpart and are left for Splink blocking.
    collision_names = {
        n
        for n in ambiguous_names
        if n in set(left_df[left_name_col]) and n in set(right_df[right_name_col])
    }
    ambiguous_left = left_df[left_df[left_name_col].isin(collision_names)].copy()
    ambiguous_right = right_df[right_df[right_name_col].isin(collision_names)].copy()
    ambiguous_left["side"] = "left"
    ambiguous_right["side"] = "right"
    ambiguous = pd.concat([ambiguous_left, ambiguous_right], ignore_index=True)

    return {"matched": matched, "ambiguous": ambiguous}
