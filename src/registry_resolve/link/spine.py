"""Build the final cross-register entity spine from already-scored pairs.

Deliberately NOT built on Splink's connected-components clustering (see
link/cluster.py's docstring for the general mega-cluster failure mode --
this module exists because that failure mode is structural here, not
incidental). Measured against the real 2026-08-01 candidate-pairs files at
threshold 0.95: 5,891 procurement supplier rows have more than one CRO
company scoring at/above threshold (worst case 54 candidates for one
row); 579 residual charities have more than one (worst case 56).
Transitive-closure clustering over that many crossing edges would merge
unrelated CRO companies together.

Instead, every non-CRO record is matched independently against its own
single best-scoring CRO candidate ("best-match-per-record"). An exact tie
for the top score is rejected outright (never resolved arbitrarily) --
picking one at random would fabricate a certainty the data doesn't
support, which this project treats as a hard line (see gold_standard/
labels.csv's own "no invented label, ever" rule -- the same principle
applies to invented links).

The spine is record-level, one row per source record across all three
registers, CRO-anchored: every CRO company appears once (link_method
CRO_ANCHOR), and every charity/procurement-supplier row appears once
carrying whichever resolution it reached (or an explicit "unmatched_*"
method if it reached none). Nothing is dropped silently.
"""

from __future__ import annotations

import hashlib

import pandas as pd

from registry_resolve.link.deterministic import LINK_METHOD_DET_EXACT, LINK_METHOD_DET_ID

LINK_METHOD_CRO_ANCHOR = "cro_anchor"
LINK_METHOD_SPLINK = "splink_ge_threshold"
LINK_METHOD_UNMATCHED_DANGLING_CRO = "unmatched_dangling_cro_number"
LINK_METHOD_UNMATCHED_TIE = "unmatched_ambiguous_tie"
LINK_METHOD_UNMATCHED_SINGLETON = "unmatched_singleton"
LINK_METHOD_UNMATCHED_SUPPLIER_GROUP = "unmatched_supplier_name_group"

SPINE_COLUMNS = [
    "entity_id",
    "source_register",
    "source_record_id",
    "name_raw",
    "name_norm",
    "legal_form",
    "county",
    "link_method",
    "matched_company_num",
    "splink_match_probability",
    "splink_runner_up_probability",
    "n_candidates_at_threshold",
    "threshold_used",
]

BEST_MATCH_COLUMNS = [
    "left_id",
    "best_right_id",
    "best_probability",
    "runner_up_probability",
    "n_candidates_at_threshold",
    "is_tie",
]


def select_best_match_per_record(
    predictions_df: pd.DataFrame,
    threshold: float,
    *,
    left_id_col: str = "unique_id_l",
    right_id_col: str = "unique_id_r",
    prob_col: str = "match_probability",
) -> pd.DataFrame:
    """Best-match-per-record over Splink's scored candidate pairs.

    For every distinct ``left_id_col`` value with >=1 candidate at or
    above ``threshold``, keep only its single highest-scoring
    ``right_id_col`` candidate. An exact tie for the top score sets
    ``is_tie=True`` and ``best_right_id=None`` -- the caller must treat
    that as unresolved, not pick one side of the tie.

    Vectorised (no per-group Python loop) -- the real procurement<->CRO
    prediction file has ~2.7M rows; a groupby().apply() loop over tens of
    thousands of groups was measurably slower in testing than sort+rank.
    """
    above = predictions_df.loc[
        predictions_df[prob_col] >= threshold, [left_id_col, right_id_col, prob_col]
    ]
    if len(above) == 0:
        return pd.DataFrame(columns=BEST_MATCH_COLUMNS)

    above = above.rename(
        columns={left_id_col: "left_id", right_id_col: "right_id", prob_col: "probability"}
    )
    above = above.sort_values(["left_id", "probability"], ascending=[True, False], kind="mergesort")

    grouped = above.groupby("left_id", sort=False)
    n_candidates = grouped["probability"].transform("size")
    max_prob = grouped["probability"].transform("max")
    is_at_max = above["probability"] == max_prob
    tie_count = is_at_max.groupby(above["left_id"]).transform("sum")
    above = above.assign(n_candidates_at_threshold=n_candidates, is_tie=tie_count > 1)

    rank = above.groupby("left_id")["probability"].rank(method="first", ascending=False)
    best = above.loc[rank == 1].copy()
    best["best_right_id"] = best["right_id"].where(~best["is_tie"], None)
    best = best.rename(columns={"probability": "best_probability"}).drop(columns=["right_id"])

    runner_up = above.loc[rank == 2, ["left_id", "probability"]].rename(
        columns={"probability": "runner_up_probability"}
    )

    out = best.merge(runner_up, on="left_id", how="left")
    return out[BEST_MATCH_COLUMNS].reset_index(drop=True)


def supplier_group_entity_id(name_norm: object, row_id: str) -> str:
    """Provisional entity id for an unresolved procurement supplier row.

    Rows sharing an identical normalised name are grouped under one id
    (deterministic string equality -- the same standard Tier-1 exact-name
    matching uses, just not crossing registers). A null/blank name_norm
    can't be grouped meaningfully, so it gets its own per-row id instead
    of being silently lumped in with every other nameless row.
    """
    if name_norm is None or (isinstance(name_norm, float) and pd.isna(name_norm)):
        name_norm = ""
    name_norm = str(name_norm).strip()
    if not name_norm:
        return f"suprow:{row_id}"
    digest = hashlib.sha256(name_norm.encode("utf-8")).hexdigest()[:12]
    return f"supname:{digest}"


def build_entity_spine(
    cro_df: pd.DataFrame,
    charities_df: pd.DataFrame,
    suppliers_df: pd.DataFrame,
    tier0_df: pd.DataFrame,
    tier1_matched_df: pd.DataFrame,
    splink1_best: pd.DataFrame,
    splink2_best: pd.DataFrame,
    *,
    threshold: float,
    spine_built_at: str,
) -> pd.DataFrame:
    """Assemble the record-level entity spine. See module docstring for design.

    Column expectations (already-normalised frames, native id dtypes):
      cro_df: company_num, name_raw, name_norm, legal_form, county
      charities_df: 'Registered Charity Number', name_raw, name_norm,
        legal_form, county, cro_number_norm (nullable)
      suppliers_df: name_raw, name_norm, legal_form; row position is the
        id Splink Model 2 used (see scripts/02's `unique_id =
        procurement_for_link.index.astype(str)`) -- this function derives
        it the same way, from suppliers_df's row order, so suppliers_df
        MUST be passed in the same order it was normalised in.
      tier0_df / tier1_matched_df: 'Registered Charity Number', 'company_num'
        (as produced by link/deterministic.py, unsuffixed on both)
      splink1_best / splink2_best: output of select_best_match_per_record,
        left_id = charity id / procurement positional id (str),
        best_right_id = company_num (str)

    Precedence per charity: det_id > det_exact > splink_ge_threshold >
    unmatched_*. Enforced here defensively even though the upstream
    pipeline's residual logic should already make the tiers disjoint.
    """
    cro_ids_str = cro_df["company_num"].astype(str)
    cro_lookup = cro_df.assign(_id_str=cro_ids_str).set_index("_id_str")

    frames = []

    # --- CRO: every company is its own anchor -----------------------------
    cro_rows = pd.DataFrame(
        {
            "entity_id": "cro:" + cro_ids_str,
            "source_register": "cro",
            "source_record_id": cro_ids_str,
            "name_raw": cro_df["name_raw"].values,
            "name_norm": cro_df["name_norm"].values,
            "legal_form": cro_df["legal_form"].values,
            "county": cro_df["county"].values,
            "link_method": LINK_METHOD_CRO_ANCHOR,
            "matched_company_num": cro_ids_str.values,
            "splink_match_probability": pd.array([None] * len(cro_df), dtype="Float64"),
            "splink_runner_up_probability": pd.array([None] * len(cro_df), dtype="Float64"),
            "n_candidates_at_threshold": pd.array([None] * len(cro_df), dtype="Int32"),
            "threshold_used": threshold,
        }
    )
    frames.append(cro_rows)

    # --- Charities ----------------------------------------------------------
    tier0_ids = set(tier0_df["Registered Charity Number"].astype(str))
    tier1_ids = set(tier1_matched_df["Registered Charity Number"].astype(str))
    tier0_lookup = tier0_df.assign(
        _cid=tier0_df["Registered Charity Number"].astype(str),
        _company=tier0_df["company_num"].astype(str),
    ).set_index("_cid")["_company"]
    tier1_lookup = tier1_matched_df.assign(
        _cid=tier1_matched_df["Registered Charity Number"].astype(str),
        _company=tier1_matched_df["company_num"].astype(str),
    ).set_index("_cid")["_company"]
    splink1_lookup = splink1_best.set_index("left_id") if len(splink1_best) else None

    charity_rows = []
    for row in charities_df.to_dict(orient="records"):
        cid = str(row["Registered Charity Number"])
        name_raw = row["name_raw"]
        name_norm = row["name_norm"]
        legal_form = row["legal_form"]
        county = row["county"]
        cro_number_norm = row.get("cro_number_norm")
        has_cro_number = cro_number_norm is not None and not (
            isinstance(cro_number_norm, float) and pd.isna(cro_number_norm)
        )

        if cid in tier0_ids:
            matched = tier0_lookup[cid]
            method = LINK_METHOD_DET_ID
            entity_id = f"cro:{matched}"
            prob = ru_prob = n_cand = None
        elif cid in tier1_ids:
            matched = tier1_lookup[cid]
            method = LINK_METHOD_DET_EXACT
            entity_id = f"cro:{matched}"
            prob = ru_prob = n_cand = None
        elif has_cro_number:
            # Had a CRO Number that joined nothing on Tier 0 -- never
            # offered to Tier 1 or Splink by the upstream pipeline's own
            # residual logic (residual = cro_number_norm.isna() only).
            matched = None
            method = LINK_METHOD_UNMATCHED_DANGLING_CRO
            entity_id = f"chy:{cid}"
            prob = ru_prob = n_cand = None
        elif splink1_lookup is not None and cid in splink1_lookup.index:
            best = splink1_lookup.loc[cid]
            if bool(best["is_tie"]):
                matched = None
                method = LINK_METHOD_UNMATCHED_TIE
                entity_id = f"chy:{cid}"
                prob = ru_prob = None
                n_cand = best["n_candidates_at_threshold"]
            else:
                matched = best["best_right_id"]
                method = LINK_METHOD_SPLINK
                entity_id = f"cro:{matched}"
                prob = best["best_probability"]
                ru_prob = best["runner_up_probability"]
                n_cand = best["n_candidates_at_threshold"]
        else:
            matched = None
            method = LINK_METHOD_UNMATCHED_SINGLETON
            entity_id = f"chy:{cid}"
            prob = ru_prob = n_cand = None

        charity_rows.append(
            {
                "entity_id": entity_id,
                "source_register": "charities",
                "source_record_id": cid,
                "name_raw": name_raw,
                "name_norm": name_norm,
                "legal_form": legal_form,
                "county": county,
                "link_method": method,
                "matched_company_num": matched,
                "splink_match_probability": prob,
                "splink_runner_up_probability": ru_prob,
                "n_candidates_at_threshold": n_cand,
                "threshold_used": threshold,
            }
        )
    frames.append(pd.DataFrame(charity_rows, columns=SPINE_COLUMNS))

    # --- Procurement suppliers ----------------------------------------------
    suppliers = suppliers_df.reset_index(drop=True)
    row_ids = suppliers.index.astype(str)
    splink2_lookup = splink2_best.set_index("left_id") if len(splink2_best) else None

    supplier_rows = []
    for pos, row in zip(row_ids, suppliers.itertuples(index=False)):
        name_raw = row.name_raw
        name_norm = row.name_norm
        legal_form = row.legal_form

        if splink2_lookup is not None and pos in splink2_lookup.index:
            best = splink2_lookup.loc[pos]
            if bool(best["is_tie"]):
                matched = None
                method = LINK_METHOD_UNMATCHED_TIE
                entity_id = supplier_group_entity_id(name_norm, pos)
                prob = ru_prob = None
                n_cand = best["n_candidates_at_threshold"]
            else:
                matched = best["best_right_id"]
                method = LINK_METHOD_SPLINK
                entity_id = f"cro:{matched}"
                prob = best["best_probability"]
                ru_prob = best["runner_up_probability"]
                n_cand = best["n_candidates_at_threshold"]
        else:
            matched = None
            method = LINK_METHOD_UNMATCHED_SUPPLIER_GROUP
            entity_id = supplier_group_entity_id(name_norm, pos)
            prob = ru_prob = n_cand = None

        supplier_rows.append(
            {
                "entity_id": entity_id,
                "source_register": "procurement",
                "source_record_id": f"suprow:{pos}",
                "name_raw": name_raw,
                "name_norm": name_norm,
                "legal_form": legal_form,
                "county": None,
                "link_method": method,
                "matched_company_num": matched,
                "splink_match_probability": prob,
                "splink_runner_up_probability": ru_prob,
                "n_candidates_at_threshold": n_cand,
                "threshold_used": threshold,
            }
        )
    frames.append(pd.DataFrame(supplier_rows, columns=SPINE_COLUMNS))

    spine = pd.concat(frames, ignore_index=True)
    spine["spine_built_at"] = spine_built_at
    return spine[[*SPINE_COLUMNS, "spine_built_at"]]


def spine_summary(spine_df: pd.DataFrame) -> pd.DataFrame:
    """Row counts by source_register x link_method -- the table METHODS.md quotes."""
    counts = (
        spine_df.groupby(["source_register", "link_method"], dropna=False)
        .size()
        .rename("n_rows")
        .reset_index()
        .sort_values(["source_register", "n_rows"], ascending=[True, False])
        .reset_index(drop=True)
    )
    return counts
