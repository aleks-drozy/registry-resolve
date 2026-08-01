"""Regression/integration tests for scripts/04_build_entity_spine.py's
orchestration -- the underlying logic (link/spine.py) has its own unit
tests; this file exercises the real load -> integrity-check -> build ->
write sequence against tiny synthetic data/interim + data/out fixtures
shaped like the real script 02 outputs, including the positional
unique_id convention Model 2's predictions rely on.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "04_build_entity_spine.py"

# All data below is fabricated for testing only — not real CRO/Charities/procurement records.

CRO = pd.DataFrame(
    {
        "company_num": ["9001", "9002", "9003", "9004", "9005", "9006"],
        "name_raw": ["Alpha Trust", "Beta Aid Services", "Gamma Fund Ltd", "Delta Works Ltd", "Epsilon Co", "Epsilon Group"],
        "name_norm": ["ALPHA TRUST", "BETA AID SERVICES", "GAMMA FUND", "DELTA WORKS", "EPSILON CO", "EPSILON GROUP"],
        "legal_form": ["", "", "LTD", "LTD", "", ""],
        "county": ["DUBLIN", "CORK", "DUBLIN", "GALWAY", "DUBLIN", "DUBLIN"],
    }
)

CHARITIES = pd.DataFrame(
    {
        "Registered Charity Number": ["20001", "20002", "20003", "20004", "20005"],
        "name_raw": ["Alpha Trust", "Beta Aid", "Orphan Charity", "Gamma Fund CLG", "Nobody Cares CLG"],
        "name_norm": ["ALPHA TRUST", "BETA AID", "ORPHAN CHARITY", "GAMMA FUND CLG", "NOBODY CARES CLG"],
        "legal_form": ["", "", "", "CLG", "CLG"],
        "county": ["DUBLIN", "CORK", "DUBLIN", "DUBLIN", "DUBLIN"],
        "cro_number_norm": pd.array([9001, None, 9999, None, None], dtype="Int64"),
    }
)

# Positional order matters -- these ARE the row indices Model 2's
# unique_id_l refers to (0..4).
SUPPLIERS = pd.DataFrame(
    {
        "name_raw": ["Delta Works", "Ambiguous Co", "Generic Services", "Generic Services", "??"],
        "name_norm": ["DELTA WORKS", "AMBIGUOUS CO", "GENERIC SERVICES", "GENERIC SERVICES", None],
        "legal_form": ["", "", "", "", ""],
    }
)

TIER0 = pd.DataFrame({"Registered Charity Number": ["20001"], "company_num": ["9001"]})
TIER1 = pd.DataFrame({"Registered Charity Number": ["20002"], "company_num": ["9002"]})

CANDIDATES_CRO_CHARITIES = pd.DataFrame(
    {
        "unique_id_l": ["20004"],
        "unique_id_r": ["9003"],
        "match_probability": [0.97],
    }
)


def _candidates_procurement(*, corrupt_name_norm: bool = False) -> pd.DataFrame:
    delta_name = "WRONG NAME -- CORRUPTED FIXTURE" if corrupt_name_norm else "DELTA WORKS"
    return pd.DataFrame(
        {
            "unique_id_l": ["0", "1", "1"],
            "unique_id_r": ["9004", "9005", "9006"],
            "match_probability": [0.96, 0.95, 0.95],
            "name_norm_l": [delta_name, "AMBIGUOUS CO", "AMBIGUOUS CO"],
        }
    )


def _write_synthetic_data(base_dir: Path, *, corrupt_name_norm: bool = False) -> None:
    interim = base_dir / "data" / "interim"
    out = base_dir / "data" / "out"
    interim.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    CRO.to_parquet(interim / "cro_companies_normalised.parquet", index=False)
    CHARITIES.to_parquet(interim / "charities_register_normalised.parquet", index=False)
    SUPPLIERS.to_parquet(interim / "procurement_suppliers_normalised.parquet", index=False)
    TIER0.to_parquet(out / "tier0_matches.parquet", index=False)
    TIER1.to_parquet(out / "tier1_matches.parquet", index=False)
    CANDIDATES_CRO_CHARITIES.to_parquet(out / "candidate_pairs_cro_charities.parquet", index=False)
    _candidates_procurement(corrupt_name_norm=corrupt_name_norm).to_parquet(
        out / "candidate_pairs_procurement.parquet", index=False
    )


def _load_module():
    spec = importlib.util.spec_from_file_location("script_04_under_test", SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def script_run(tmp_path_factory):
    workdir = tmp_path_factory.mktemp("script04")
    _write_synthetic_data(workdir)
    mod = _load_module()

    old_cwd = os.getcwd()
    os.chdir(workdir)
    try:
        rc = mod.main([])
    finally:
        os.chdir(old_cwd)
    return rc, workdir


class TestScript04RunsWithoutCrashing:
    def test_main_returns_success(self, script_run):
        rc, _ = script_run
        assert rc == 0

    def test_entity_spine_written_with_one_row_per_source_record(self, script_run):
        _, workdir = script_run
        spine = pd.read_parquet(workdir / "data" / "out" / "entity_spine.parquet")
        assert len(spine) == len(CRO) + len(CHARITIES) + len(SUPPLIERS)

    def test_summary_and_mega_entity_files_written(self, script_run):
        _, workdir = script_run
        assert (workdir / "data" / "out" / "entity_spine_summary.csv").exists()
        assert (workdir / "data" / "out" / "entity_spine_mega_entities.csv").exists()


class TestSpineContentIsCorrect:
    @staticmethod
    def _spine(workdir: Path) -> pd.DataFrame:
        return pd.read_parquet(workdir / "data" / "out" / "entity_spine.parquet")

    def test_tier0_and_tier1_resolved(self, script_run):
        _, workdir = script_run
        spine = self._spine(workdir)
        assert spine.loc[spine["source_record_id"] == "20001", "link_method"].iloc[0] == "det_id"
        assert spine.loc[spine["source_record_id"] == "20002", "link_method"].iloc[0] == "det_exact"

    def test_dangling_cro_number_not_lost(self, script_run):
        _, workdir = script_run
        spine = self._spine(workdir)
        row = spine[spine["source_record_id"] == "20003"].iloc[0]
        assert row["link_method"] == "unmatched_dangling_cro_number"

    def test_splink_matches_resolved(self, script_run):
        _, workdir = script_run
        spine = self._spine(workdir)
        assert spine.loc[spine["source_record_id"] == "20004", "matched_company_num"].iloc[0] == "9003"
        assert spine.loc[spine["source_record_id"] == "suprow:0", "matched_company_num"].iloc[0] == "9004"

    def test_rigged_tie_is_rejected(self, script_run):
        # unique_id_l="1" (supplier row "Ambiguous Co") has TWO candidates
        # both at 0.95 -- must come out unmatched, not an arbitrary pick.
        _, workdir = script_run
        spine = self._spine(workdir)
        row = spine[spine["source_record_id"] == "suprow:1"].iloc[0]
        assert row["link_method"] == "unmatched_ambiguous_tie"
        assert pd.isna(row["matched_company_num"]) or row["matched_company_num"] is None


class TestReviewBandFlag:
    def test_review_band_written_only_when_requested(self, tmp_path):
        workdir = tmp_path / "with_review_band"
        _write_synthetic_data(workdir)
        mod = _load_module()

        old_cwd = os.getcwd()
        os.chdir(workdir)
        try:
            rc = mod.main(["--review-band"])
        finally:
            os.chdir(old_cwd)

        assert rc == 0
        assert (workdir / "data" / "out" / "splink_review_band.parquet").exists()


class TestProcurementIdIntegrityCheck:
    """Regression guard for link/spine.py's documented coupling #2: Model
    2's unique_id_l is a positional index, not a persisted id. If the
    positional name_norm ever stops matching what the prediction file
    recorded, the build must hard-fail, not silently resolve wrong rows."""

    def test_corrupted_positional_mapping_raises(self, tmp_path):
        workdir = tmp_path / "corrupted"
        _write_synthetic_data(workdir, corrupt_name_norm=True)
        mod = _load_module()

        old_cwd = os.getcwd()
        os.chdir(workdir)
        try:
            with pytest.raises(RuntimeError, match="integrity check FAILED"):
                mod.main([])
        finally:
            os.chdir(old_cwd)

    def test_uncorrupted_data_passes_the_check(self, script_run):
        # script_run already ran main() successfully against the
        # uncorrupted fixture -- reaching rc==0 IS the passing assertion.
        rc, _ = script_run
        assert rc == 0
