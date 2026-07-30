#!/usr/bin/env python
"""Normalise ingested data, run deterministic Tier-0/Tier-1, then the two
Splink residual link jobs, writing scored candidate pairs to data/out/.

Prerequisite: scripts/01_ingest.py has been run and data/interim/*.parquet
exist. This script does not download anything itself.

    python scripts/02_normalise_and_link.py

Outputs:
  data/interim/*_normalised.parquet   -- per-source, with name/address features
  data/out/tier0_matches.parquet      -- CRO-number ID-linked pairs
  data/out/tier0_coverage_report.csv  -- computed coverage % by governing form
  data/out/tier1_matches.parquet      -- unique exact-name matches
  data/out/tier1_ambiguous.parquet    -- exact-name collisions, NOT auto-linked
  data/out/blocking_comparison_table.csv  -- B1-B6 comparisons/recall table
  data/out/candidate_pairs_cro_charities.parquet  -- Splink Model 1 predictions
  data/out/candidate_pairs_procurement.parquet    -- Splink Model 2 predictions

No threshold is applied anywhere in this script. No precision/recall claim
is made -- that only happens after gold_standard/labels.csv has real labels
(see gold/evaluate.py).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from registry_resolve.ingest.charities import normalise_cro_number
from registry_resolve.link.blocking import (
    add_first_last_token,
    add_name_prefix,
    add_phonetic_key,
    add_phonetic_key_array,
    add_rarest_token,
    blocking_comparison_table,
)
from registry_resolve.link.deterministic import tier0_coverage_report, tier0_id_join, tier1_exact_name_join
from registry_resolve.link.splink_model import build_settings_cro_charities, build_settings_procurement, train_and_predict
from registry_resolve.normalise.addresses import combine_cro_address, eircode_routing_key, extract_county, normalise_eircode
from registry_resolve.normalise.names import build_name_features
from registry_resolve.normalise.suppliers import build_supplier_variants, detect_delimiter, explode_suppliers

DATA_INTERIM = Path("data/interim")
DATA_OUT = Path("data/out")


def _apply_name_features(df: pd.DataFrame, name_col: str) -> pd.DataFrame:
    feats = df[name_col].fillna("").apply(build_name_features).apply(pd.Series)
    return pd.concat([df.reset_index(drop=True), feats.reset_index(drop=True)], axis=1)


def _apply_blocking_keys(df: pd.DataFrame) -> pd.DataFrame:
    df = add_name_prefix(df)
    df = add_rarest_token(df)
    df = add_phonetic_key(df)
    df = add_phonetic_key_array(df)
    df = add_first_last_token(df)
    return df


def normalise_cro(df: pd.DataFrame) -> pd.DataFrame:
    df = _apply_name_features(df, "company_name")
    df["address_combined"] = df.apply(
        lambda r: combine_cro_address(
            r.get("company_address_1"), r.get("company_address_2"),
            r.get("company_address_3"), r.get("company_address_4"),
        ),
        axis=1,
    )
    df["county"] = df["address_combined"].apply(extract_county)
    df["eircode"] = df["eircode"].apply(normalise_eircode)
    df["eircode_routing_key"] = df["eircode"].apply(eircode_routing_key)
    df = _apply_blocking_keys(df)
    return df


def normalise_charities(df: pd.DataFrame) -> pd.DataFrame:
    df = _apply_name_features(df, "Registered Charity Name")
    df["cro_number_norm"] = normalise_cro_number(df["CRO Number"])
    df["county"] = df["Primary Address"].apply(extract_county)
    df = _apply_blocking_keys(df)
    return df


def normalise_procurement(df: pd.DataFrame) -> pd.DataFrame:
    delim = detect_delimiter(df["Awarded Suppliers"].dropna().tolist())
    print(f"[normalise] detected procurement supplier delimiter: {delim!r}")
    exploded = explode_suppliers(df, "Awarded Suppliers", delim, id_columns=["Tender ID"])
    variants = exploded["supplier_name_raw"].apply(build_supplier_variants).apply(pd.Series)
    exploded = pd.concat([exploded.reset_index(drop=True), variants.reset_index(drop=True)], axis=1)
    exploded = _apply_name_features(exploded, "legal_name_variant")
    exploded = _apply_blocking_keys(exploded)
    return exploded


def main() -> int:
    DATA_OUT.mkdir(parents=True, exist_ok=True)

    cro_path = DATA_INTERIM / "cro_companies.parquet"
    charities_path = DATA_INTERIM / "charities_register.parquet"
    procurement_path = DATA_INTERIM / "procurement_awards.parquet"
    for p in (cro_path, charities_path, procurement_path):
        if not p.exists():
            print(f"Missing {p} -- run scripts/01_ingest.py first.")
            return 1

    cro_df = normalise_cro(pd.read_parquet(cro_path))
    charities_df = normalise_charities(pd.read_parquet(charities_path))
    procurement_df = normalise_procurement(pd.read_parquet(procurement_path))

    cro_df.to_parquet(DATA_INTERIM / "cro_companies_normalised.parquet", index=False)
    charities_df.to_parquet(DATA_INTERIM / "charities_register_normalised.parquet", index=False)
    procurement_df.to_parquet(DATA_INTERIM / "procurement_suppliers_normalised.parquet", index=False)

    # --- Tier 0 --------------------------------------------------------
    tier0 = tier0_id_join(charities_df, cro_df)
    tier0.to_parquet(DATA_OUT / "tier0_matches.parquet", index=False)
    coverage = tier0_coverage_report(charities_df, tier0)
    coverage.to_csv(DATA_OUT / "tier0_coverage_report.csv", index=False)
    print(f"[tier0] {len(tier0)} ID-linked pairs; coverage report written")
    print(coverage.to_string(index=False))

    # --- Tier 1 (residual: charities with no CRO number) ----------------
    residual_charities = charities_df[charities_df["cro_number_norm"].isna()]
    tier1 = tier1_exact_name_join(
        residual_charities, cro_df, left_id_col="Registered Charity Number", right_id_col="company_num"
    )
    tier1["matched"].to_parquet(DATA_OUT / "tier1_matches.parquet", index=False)
    tier1["ambiguous"].to_parquet(DATA_OUT / "tier1_ambiguous.parquet", index=False)
    print(f"[tier1] {len(tier1['matched'])} exact-name matches, {len(tier1['ambiguous'])} ambiguous rows")

    # --- Blocking comparison table (against the Tier-0 truth set) -------
    truth_pairs = set(zip(tier0["Registered Charity Number"], tier0["company_num"]))
    still_unmatched_charities = residual_charities[
        ~residual_charities["Registered Charity Number"].isin(tier1["matched"].get("Registered Charity Number", []))
    ]
    comparison_table = blocking_comparison_table(
        still_unmatched_charities, cro_df, truth_pairs, "Registered Charity Number", "company_num"
    )
    comparison_table.to_csv(DATA_OUT / "blocking_comparison_table.csv", index=False)
    print("[blocking] comparison table:")
    print(comparison_table.to_string(index=False))

    # --- Splink Model 1: CRO <-> Charities residual ----------------------
    from splink import DuckDBAPI, Linker, block_on

    charities_for_link = still_unmatched_charities.rename(
        columns={"Registered Charity Number": "unique_id"}
    ).copy()
    cro_for_link = cro_df.rename(columns={"company_num": "unique_id"}).copy()

    settings1 = build_settings_cro_charities()
    linker1 = Linker(
        [charities_for_link, cro_for_link], settings1, DuckDBAPI(),
        input_table_aliases=["charities", "cro"],
    )
    predictions1 = train_and_predict(linker1, em_blocking_rules=[block_on("legal_form")])
    predictions1.as_pandas_dataframe().to_parquet(
        DATA_OUT / "candidate_pairs_cro_charities.parquet", index=False
    )
    print("[splink] Model 1 (CRO<->Charities) predictions written")

    # --- Splink Model 2: Procurement <-> entity spine --------------------
    # The "entity spine" for Model 2 is, at minimum, the CRO table (every
    # legal entity in the state) -- richer spine construction (adding
    # already-linked charities) is a Phase 2 refinement, not required for
    # Slice 1's candidate-generation deliverable.
    procurement_for_link = procurement_df.reset_index(drop=True).copy()
    procurement_for_link["unique_id"] = procurement_for_link.index
    # TODO before relying on the temporal-plausibility comparison for real:
    # confirm "Notice Published Date / Contract Created Date" is already
    # ISO 'YYYY-MM-DD' in the live file. splink_model.py's custom comparison
    # does a lexicographic string comparison and silently gives wrong
    # answers on a non-ISO format (e.g. DD/MM/YYYY) -- verify on a sample of
    # the live column before trusting this comparison's output.
    procurement_for_link["award_date"] = procurement_for_link[
        "Notice Published Date / Contract Created Date"
    ].astype("string")
    procurement_for_link["company_reg_date"] = pd.array([None] * len(procurement_for_link), dtype="string")
    procurement_for_link["comp_dissolved_date"] = pd.array([None] * len(procurement_for_link), dtype="string")

    spine_for_link = cro_df.rename(columns={"company_num": "unique_id"}).copy()
    spine_for_link["award_date"] = pd.array([None] * len(spine_for_link), dtype="string")

    settings2 = build_settings_procurement()
    linker2 = Linker(
        [procurement_for_link, spine_for_link], settings2, DuckDBAPI(),
        input_table_aliases=["procurement", "spine"],
    )
    predictions2 = train_and_predict(linker2, em_blocking_rules=[block_on("legal_form")])
    predictions2.as_pandas_dataframe().to_parquet(
        DATA_OUT / "candidate_pairs_procurement.parquet", index=False
    )
    print("[splink] Model 2 (Procurement<->spine) predictions written")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
