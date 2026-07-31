"""Regression tests for scripts/02_normalise_and_link.py's orchestration.

These pin three previously-reproduced orchestration bugs (the underlying
library functions have their own unit tests and were never the problem):

1. KeyError 'eircode_routing_key' — normalise_charities() never produces an
   eircode column (the register has only free-text 'Primary Address'), but
   blocking rule B4 required one. Fixed by dropping B4 from the
   CRO<->Charities model (blocking rules AND comparison-table call).
2. Splink "Could not parse input column" — the charities frame reached the
   Linker still carrying raw source columns like
   'Charity Classification: Primary [Secondary (Sub)]'. Fixed by projecting
   both models' frames down to only the columns the settings reference.
3. Blocking recall guaranteed 0.0000 — truth pairs were built from
   tier0-linked charities (WITH a CRO number) but evaluated against the
   residual population (WITHOUT one), two sets disjoint by construction;
   and tier0's company_num was Int64 while cro_df's was str, so even a
   correct pair failed the set intersection on dtype. Fixed by measuring
   recall on the population where truth is known and normalising the join
   key to one string form on both sides.

The whole script is run once (module-scoped fixture) against small
synthetic parquet fixtures in a tmp data/interim, mirroring the real
per-source schemas including the SQL-hostile raw column names.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "02_normalise_and_link.py"


def _write_synthetic_interim(interim_dir: Path) -> None:
    """Tiny fabricated frames with the same column structure as the real
    ingest outputs (including the raw column names Splink cannot parse)."""
    interim_dir.mkdir(parents=True, exist_ok=True)

    cro = pd.DataFrame(
        {
            "company_num": ["1001", "1002", "1003", "1004", "1005", "1006", "1007"],
            "company_name": [
                "ALPHA TRUST",
                "BETA AID SERVICES",
                "OMEGA COMMUNITY FOUNDATION",
                "DELTA WORKS",
                "EPSILON TRADING LIMITED",
                "SAR GROUP LIMITED",
                "GENERIC IRELAND SOLUTIONS",
            ],
            "company_address_1": ["1 MAIN ST"] * 7,
            "company_address_2": [None] * 7,
            "company_address_3": [None] * 7,
            "company_address_4": [
                "DUBLIN", "CORK", "DUBLIN", "DUBLIN", "GALWAY", "DUBLIN", "DUBLIN",
            ],
            "eircode": [
                "D01AB12", "T12CD34", "D02EF56", "D04GH78", "H91XY22", "D06JK11", "D01ZZ88",
            ],
            "company_reg_date": [
                "2010-01-01", "2012-05-01", "2015-03-01", "2016-01-01",
                "2015-01-01", "2018-01-01", "2019-01-01",
            ],
            "comp_dissolved_date": pd.array([None] * 7, dtype="string"),
        }
    )
    cro.to_parquet(interim_dir / "cro_companies.parquet", index=False)

    charities = pd.DataFrame(
        {
            "Registered Charity Number": ["20001", "20002", "20003", "20004", "20005"],
            "Registered Charity Name": [
                "ALPHA TRUST",            # tier0: CRO Number 1001
                "BETA AID SERVICES",      # tier0: CRO Number 1002
                "OMEGA COMMUNITY FUND",   # residual -> Splink
                "DELTA WORKS AID",        # residual -> Splink
                "EPSILON TRADING",        # residual -> Splink
            ],
            "Also Known As": [None] * 5,
            "Status": ["Registered"] * 5,
            # The raw column name that crashed Splink's column parser (bug 2)
            # must be present so the projection fix is actually exercised.
            "Charity Classification: Primary [Secondary (Sub)]": [
                "Social [Community (Local)]"
            ] * 5,
            "Primary Address": [
                "12 MAIN STREET, DUBLIN",
                "5 QUAY ROAD, CORK",
                "8 PARK LANE, DUBLIN",
                "3 HIGH STREET, DUBLIN",
                "GALWAY CITY, GALWAY",
            ],
            "Also Operates In": [None] * 5,
            "Governing Form": ["CLG", "CLG", "Trust", "Trust", "Association"],
            "CRO Number": ["1001", "1002", None, None, None],
            "Country Established": ["Ireland"] * 5,
            "Charitable Purpose": ["Community welfare"] * 5,
            "Charitable Objects": ["Fabricated test objects"] * 5,
        }
    )
    charities.to_parquet(interim_dir / "charities_register.parquet", index=False)

    procurement = pd.DataFrame(
        {
            "Tender ID": ["T1", "T2", "T3"],
            "Awarded Suppliers": [
                " Epsilon Trading Ltd trading as Epsilon",
                " SAR Group",
                "Generic Ireland Services",
            ],
            "Notice Published Date / Contract Created Date": [
                "2021-06-01", "2020-01-01", "2022-03-15",
            ],
            # Raw columns with SQL-hostile names that survive explode() and
            # must be projected away before the Linker (bug 2, Model 2 side).
            "Sum of Awarded Value (€)": ["10000", "20000", "30000"],
            "Tender/Contract Name": ["Works A", "Works B", "Works C"],
        }
    )
    procurement.to_parquet(interim_dir / "procurement_awards.parquet", index=False)


@pytest.fixture(scope="module")
def script_run(tmp_path_factory):
    """Run scripts/02 main() once against synthetic fixtures; share the result."""
    pytest.importorskip("duckdb")
    pytest.importorskip("splink")

    workdir = tmp_path_factory.mktemp("script02")
    _write_synthetic_interim(workdir / "data" / "interim")

    spec = importlib.util.spec_from_file_location("script_02_under_test", SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    old_cwd = os.getcwd()
    os.chdir(workdir)
    try:
        rc = mod.main()
    finally:
        os.chdir(old_cwd)
    return rc, workdir


class TestScript02RunsWithoutCrashing:
    """Regression for bugs 1 and 2: the two crash points must both be past."""

    def test_main_returns_success(self, script_run):
        rc, _ = script_run
        assert rc == 0

    def test_blocking_comparison_table_written(self, script_run):
        # Bug 1's crash point: KeyError 'eircode_routing_key' inside the
        # blocking comparison. Reaching a written CSV means B4 is gone.
        _, workdir = script_run
        assert (workdir / "data" / "out" / "blocking_comparison_table.csv").exists()

    def test_splink_predictions_written_for_both_models(self, script_run):
        # Bug 2's crash point: Linker construction on frames still carrying
        # 'Charity Classification: Primary [Secondary (Sub)]' etc.
        _, workdir = script_run
        out = workdir / "data" / "out"
        model1 = pd.read_parquet(out / "candidate_pairs_cro_charities.parquet")
        model2 = pd.read_parquet(out / "candidate_pairs_procurement.parquet")
        assert len(model1) > 0
        assert "match_probability" in model1.columns
        assert len(model2) > 0
        assert "match_probability" in model2.columns

    def test_b4_absent_from_comparison_table(self, script_run):
        _, workdir = script_run
        table = pd.read_csv(workdir / "data" / "out" / "blocking_comparison_table.csv")
        assert "B4" not in set(table["rule_id"])
        assert set(table["rule_id"]) == {"B1", "B2", "B3", "B5", "B6"}


class TestBlockingRecallIsReal:
    """Regression for bug 3: recall must be measured against the population
    where ground truth exists, with consistent join-key dtypes — the fixture
    is rigged so both tier0-linked charities are recoverable by B1/B3/B5,
    hence B6 recall must come back exactly 1.0, not 0.0."""

    @staticmethod
    def _table(workdir: Path) -> pd.DataFrame:
        return pd.read_csv(workdir / "data" / "out" / "blocking_comparison_table.csv")

    def test_truth_set_is_the_tier0_pairs(self, script_run):
        _, workdir = script_run
        table = self._table(workdir)
        # Two charities have a CRO number and both ID-join successfully.
        assert (table["truth_pairs_total"] == 2).all()

    def test_b6_recall_is_one_when_truth_pairs_are_recoverable(self, script_run):
        _, workdir = script_run
        table = self._table(workdir)
        b6 = table[table["rule_id"] == "B6"].iloc[0]
        assert b6["truth_pairs_recovered"] == 2
        assert b6["recall"] == 1.0

    def test_exact_name_rules_each_recover_both_truth_pairs(self, script_run):
        # Both truth pairs are exact-name, same-county matches, so B1
        # (prefix4+county), B3 (phonetic), and B5 (first+last token) must
        # each individually report recall 1.0 — any dtype mismatch or wrong
        # population would drag these to 0.0.
        _, workdir = script_run
        table = self._table(workdir)
        for rule in ("B1", "B3", "B5"):
            row = table[table["rule_id"] == rule].iloc[0]
            assert row["recall"] == 1.0, f"{rule} recall should be 1.0, got {row['recall']}"

    def test_recall_not_uniformly_zero(self, script_run):
        # The literal symptom of bug 3: every rule reporting 0.0000.
        _, workdir = script_run
        table = self._table(workdir)
        assert (table["recall"] > 0).any()
