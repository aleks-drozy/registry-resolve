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


def _company_num_as_str(series: pd.Series) -> pd.Series:
    """Normalise a company-number column to one canonical string form.

    tier0_id_join coerces company_num to Int64 while cro_df's raw column is
    str — routing both through to_numeric->Int64->string guarantees the same
    representation on both sides of any set/equality comparison.
    """
    return pd.to_numeric(series, errors="coerce").astype("Int64").astype("string")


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
    tier1 = tier1_exact_name_join(residual_charities, cro_df)
    tier1["matched"].to_parquet(DATA_OUT / "tier1_matches.parquet", index=False)
    tier1["ambiguous"].to_parquet(DATA_OUT / "tier1_ambiguous.parquet", index=False)
    print(f"[tier1] {len(tier1['matched'])} exact-name matches, {len(tier1['ambiguous'])} ambiguous rows")

    still_unmatched_charities = residual_charities[
        ~residual_charities["Registered Charity Number"].isin(tier1["matched"].get("Registered Charity Number", []))
    ]

    # --- Blocking comparison table (against the Tier-0 truth set) -------
    # Recall can only be measured where ground truth is known: charities
    # WITH a CRO number, whose true CRO counterpart is the Tier-0 ID join.
    # The question the table answers is "had we NOT had the ID, would each
    # rule's candidate generation have recovered these known-true pairs?".
    # (Evaluating the rules on the residual population instead would compare
    # against a truth set that cannot overlap it by construction, and would
    # report 0.0 recall for every rule.)
    #
    # The join key must also be one consistent dtype on both sides: tier0's
    # company_num comes back Int64 from tier0_id_join while cro_df's stays
    # str, and a set intersection over mismatched dtypes silently recovers
    # nothing.
    truth_pairs = set(
        zip(
            tier0["Registered Charity Number"].astype("string"),
            _company_num_as_str(tier0["company_num"]),
        )
    )
    charities_truth_population = charities_df[charities_df["cro_number_norm"].notna()].copy()
    charities_truth_population["Registered Charity Number"] = charities_truth_population[
        "Registered Charity Number"
    ].astype("string")
    cro_for_blocking = cro_df.copy()
    cro_for_blocking["company_num"] = _company_num_as_str(cro_for_blocking["company_num"])

    # B4 (eircode routing key) is dropped for the CRO<->Charities model: the
    # charities register has no eircode field at all (only free-text
    # "Primary Address"). Decision 2026-07-31: drop the rule rather than
    # regex-mine eircodes out of free text. B6 is the union of the remaining
    # rules, matching blocking_rules_cro_charities() at prediction time.
    cro_charities_rule_ids = ["B1", "B2", "B3", "B5"]
    comparison_table = blocking_comparison_table(
        charities_truth_population,
        cro_for_blocking,
        truth_pairs,
        "Registered Charity Number",
        "company_num",
        rule_ids=[*cro_charities_rule_ids, "B6"],
        union_rule_ids=cro_charities_rule_ids,
    )
    comparison_table.to_csv(DATA_OUT / "blocking_comparison_table.csv", index=False)
    print("[blocking] comparison table:")
    print(comparison_table.to_string(index=False))

    # --- Splink Model 1: CRO <-> Charities residual ----------------------
    from splink import DuckDBAPI, Linker, block_on

    # Splink parses EVERY column on its input frames, so raw source names
    # like 'Charity Classification: Primary [Secondary (Sub)]' (colons /
    # brackets / parens) crash Linker construction with "Could not parse
    # input column". Hand the Linker only the columns the settings and
    # blocking rules actually reference, all with clean SQL-safe
    # identifiers. For a link_only job every referenced column must also
    # exist on BOTH frames (see splink_model.py's docstring), so the
    # charities side carries eircode/eircode_routing_key as all-null string
    # columns — the eircode comparison's is_null_level bucket absorbs them.
    splink1_columns = [
        "unique_id",
        "name_norm",            # NameComparison
        "phonetic_key_arr",     # NameComparison dmeta_col_name
        "name_core",            # JaccardAtThresholds
        "legal_form",           # ExactMatch + EM blocking
        "eircode",              # eircode CustomComparison
        "eircode_routing_key",  # eircode CustomComparison
        "name_prefix4", "county",         # B1
        "rarest_token",                   # B2
        "phonetic_key",                   # B3
        "first_token", "last_token",      # B5
    ]

    charities_for_link = still_unmatched_charities.rename(
        columns={"Registered Charity Number": "unique_id"}
    ).copy()
    charities_for_link["eircode"] = pd.array([None] * len(charities_for_link), dtype="string")
    charities_for_link["eircode_routing_key"] = pd.array(
        [None] * len(charities_for_link), dtype="string"
    )
    charities_for_link = charities_for_link[splink1_columns]
    cro_for_link = cro_df.rename(columns={"company_num": "unique_id"})[splink1_columns].copy()

    settings1 = build_settings_cro_charities()
    linker1 = Linker(
        [charities_for_link, cro_for_link], settings1, DuckDBAPI(),
        input_table_aliases=["charities", "cro"],
    )
    # EM blocking rule: NOT legal_form. Verified 2026-07-31 against the real
    # 821,287-row CRO table: legal_form == "LTD" alone covers 757,606 rows
    # (92%), so blocking EM training on legal_form pairs that one bucket
    # against ~30k matching procurement rows -- ~23 BILLION comparisons,
    # confirmed via splink.blocking_analysis.count_comparisons_from_blocking_rule
    # (this is what actually hung the pipeline for 3+ hours before being
    # killed). first_token has 272,340 distinct values with the same
    # worst-case bucket ("THE", ~1.7%) and measures at ~23.3M comparisons for
    # the procurement<->CRO model -- confirmed tractable, and it is a
    # genuinely different (looser) rule from prediction rule B5
    # (first_token + last_token together), not a reuse of it.
    predictions1 = train_and_predict(linker1, em_blocking_rules=[block_on("first_token")])
    # .to_parquet() runs a native DuckDB "COPY ... TO parquet" and never
    # materialises the full result as a pandas object array -- verified
    # 2026-08-01: .as_pandas_dataframe().to_parquet() crashed with
    # numpy.core._exceptions.ArrayMemoryError on Model 2's real 2.74M-row
    # result (pandas' block-consolidation step tries to np.vstack a 27-column
    # object array in one shot). Use the direct export for both models.
    predictions1.to_parquet(
        str(DATA_OUT / "candidate_pairs_cro_charities.parquet"), overwrite=True
    )
    print("[splink] Model 1 (CRO<->Charities) predictions written")

    # --- Splink Model 2: Procurement <-> entity spine --------------------
    # The "entity spine" for Model 2 is, at minimum, the CRO table (every
    # legal entity in the state) -- richer spine construction (adding
    # already-linked charities) is a Phase 2 refinement, not required for
    # Slice 1's candidate-generation deliverable.
    # Same projection discipline as Model 1: only the columns the settings /
    # blocking rules reference reach the Linker (raw procurement columns
    # like 'Sum of Awarded Value (€)' or the 'Notice Published Date /
    # Contract Created Date' name itself are unparseable to Splink). Date
    # columns are forced to pandas "string" dtype on both sides so an
    # all-null side cannot be inferred as INTEGER (see splink_model.py's
    # docstring), and unique_id is str on both frames so the link_only
    # union has one consistent id type.
    splink2_columns = [
        "unique_id",
        "name_norm",         # NameComparison
        "phonetic_key_arr",  # NameComparison dmeta_col_name
        "name_core",         # JaccardAtThresholds
        "legal_form",        # ExactMatch + EM blocking
        "award_date", "company_reg_date", "comp_dissolved_date",  # temporal plausibility
        "rarest_token",               # B2
        "phonetic_key",               # B3
        "first_token", "last_token",  # B5
    ]

    procurement_for_link = procurement_df.reset_index(drop=True).copy()
    procurement_for_link["unique_id"] = procurement_for_link.index.astype(str)
    # Confirmed 2026-08-01 (the TODO this replaces): the live column is
    # "DD/MM/YYYY" (e.g. "31/03/2026"), NOT ISO -- verified directly against
    # the real downloaded data. splink_model.py's temporal-plausibility
    # comparison does a lexicographic string comparison, which only gives
    # correct chronological ordering for ISO 'YYYY-MM-DD' strings; comparing
    # "DD/MM/YYYY" text lexicographically is close to meaningless (e.g.
    # "31/03/2026" sorts after "01/01/2010" only because '3' > '0' as the
    # first character, nothing to do with which date is actually later).
    # Parse explicitly with dayfirst=True (matching the confirmed format,
    # not pandas' format-guessing heuristic) and reformat to ISO so the
    # existing lexicographic comparison in splink_model.py becomes correct
    # without needing to change the comparison SQL itself.
    award_date_parsed = pd.to_datetime(
        procurement_for_link["Notice Published Date / Contract Created Date"],
        format="%d/%m/%Y",
        errors="coerce",
    )
    unparseable = (
        procurement_for_link["Notice Published Date / Contract Created Date"].notna()
        & award_date_parsed.isna()
    ).sum()
    if unparseable:
        print(
            f"[normalise] WARNING: {unparseable} procurement award date(s) did not "
            "match the expected DD/MM/YYYY format and became null -- the source "
            "format may have changed, investigate rather than ignore."
        )
    procurement_for_link["award_date"] = award_date_parsed.dt.strftime("%Y-%m-%d").astype("string")
    procurement_for_link["company_reg_date"] = pd.array([None] * len(procurement_for_link), dtype="string")
    procurement_for_link["comp_dissolved_date"] = pd.array([None] * len(procurement_for_link), dtype="string")
    procurement_for_link = procurement_for_link[splink2_columns]

    spine_for_link = cro_df.rename(columns={"company_num": "unique_id"}).copy()
    spine_for_link["unique_id"] = spine_for_link["unique_id"].astype(str)
    spine_for_link["award_date"] = pd.array([None] * len(spine_for_link), dtype="string")
    spine_for_link["company_reg_date"] = spine_for_link["company_reg_date"].astype("string")
    spine_for_link["comp_dissolved_date"] = spine_for_link["comp_dissolved_date"].astype("string")
    spine_for_link = spine_for_link[splink2_columns]

    settings2 = build_settings_procurement()
    linker2 = Linker(
        [procurement_for_link, spine_for_link], settings2, DuckDBAPI(),
        input_table_aliases=["procurement", "spine"],
    )
    # See Model 1's comment above -- same legal_form blocking-explosion issue,
    # confirmed measured for this exact model at ~23.3M comparisons on
    # first_token vs an intractable ~23 billion on legal_form.
    predictions2 = train_and_predict(linker2, em_blocking_rules=[block_on("first_token")])
    predictions2.to_parquet(
        str(DATA_OUT / "candidate_pairs_procurement.parquet"), overwrite=True
    )
    print("[splink] Model 2 (Procurement<->spine) predictions written")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
