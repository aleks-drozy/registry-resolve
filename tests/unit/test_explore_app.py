import pandas as pd
import pytest

from registry_resolve.explore.app import (
    entity_size_distribution,
    load_entity_members,
    load_resolution_summary,
    load_tier0_coverage_table,
    match_quality_table,
    normalise_search_query,
    reliability_summary,
    search_entities,
)

# All data below is fabricated for testing only — not real spine records.

SPINE_ROWS = pd.DataFrame(
    {
        "entity_id": ["cro:1001", "cro:1001", "cro:1001", "cro:1002", "chy:20005"],
        "source_register": ["cro", "charities", "procurement", "cro", "charities"],
        "source_record_id": ["1001", "20001", "suprow:0", "1002", "20005"],
        "name_raw": ["Cairdeas Trust", "Cairdeas", "Cairdeas Charity", "Beta Aid Ltd", "Nobody Cares"],
        "name_norm": ["CAIRDEAS TRUST", "CAIRDEAS", "CAIRDEAS CHARITY", "BETA AID", "NOBODY CARES"],
        "legal_form": ["", "", "", "LTD", "CLG"],
        "county": ["DUBLIN", "DUBLIN", None, "CORK", "DUBLIN"],
        "link_method": ["cro_anchor", "det_id", "splink_ge_threshold", "cro_anchor", "unmatched_singleton"],
        "matched_company_num": ["1001", "1001", "1001", "1002", None],
        "splink_match_probability": [None, None, 0.97, None, None],
        "splink_runner_up_probability": [None, None, None, None, None],
        "n_candidates_at_threshold": [None, None, 1, None, None],
        "threshold_used": [0.95] * 5,
    }
)


@pytest.fixture
def spine_path(tmp_path):
    path = tmp_path / "entity_spine.parquet"
    SPINE_ROWS.to_parquet(path, index=False)
    return path


class TestNormaliseSearchQuery:
    def test_diacritics_folded_same_as_spine_build(self):
        assert normalise_search_query("Cáirdeas") == "CAIRDEAS"

    def test_blank_query_returns_none(self):
        assert normalise_search_query("") is None
        assert normalise_search_query("   ") is None

    def test_none_query_returns_none(self):
        assert normalise_search_query(None) is None


class TestSearchEntities:
    def test_finds_entity_by_partial_name(self, spine_path):
        results = search_entities(spine_path, "CAIRDEAS")
        assert len(results) == 1
        assert results.iloc[0]["entity_id"] == "cro:1001"
        assert results.iloc[0]["n_records"] == 3

    def test_no_match_returns_empty_frame(self, spine_path):
        results = search_entities(spine_path, "NO SUCH ENTITY ANYWHERE")
        assert len(results) == 0

    def test_respects_limit(self, spine_path):
        results = search_entities(spine_path, "", limit=1)
        assert len(results) == 1

    def test_multiple_entities_ranked_by_record_count(self, spine_path):
        results = search_entities(spine_path, "")
        assert results.iloc[0]["entity_id"] == "cro:1001"  # 3 records, largest first


class TestLoadEntityMembers:
    def test_returns_all_members_of_one_entity(self, spine_path):
        members = load_entity_members(spine_path, "cro:1001")
        assert len(members) == 3
        assert set(members["source_register"]) == {"cro", "charities", "procurement"}

    def test_unknown_entity_returns_empty_frame(self, spine_path):
        members = load_entity_members(spine_path, "cro:nonexistent")
        assert len(members) == 0

    def test_display_columns_only_no_internal_columns_leaked(self, spine_path):
        members = load_entity_members(spine_path, "cro:1001")
        assert "threshold_used" not in members.columns
        assert "entity_id" in members.columns


class TestEntitySizeDistribution:
    def test_distribution_computed_without_full_pandas_load(self, spine_path):
        dist = entity_size_distribution(spine_path)
        # cro:1001 has 3 members, cro:1002 and chy:20005 have 1 each.
        row_3 = dist[dist["cluster_size"] == 3].iloc[0]
        assert row_3["num_clusters"] == 1
        row_1 = dist[dist["cluster_size"] == 1].iloc[0]
        assert row_1["num_clusters"] == 2


class TestLoadResolutionSummary:
    def test_reads_csv_as_is(self, tmp_path):
        path = tmp_path / "summary.csv"
        pd.DataFrame({"source_register": ["cro"], "link_method": ["cro_anchor"], "n_rows": [5]}).to_csv(
            path, index=False
        )
        out = load_resolution_summary(path)
        assert out.iloc[0]["n_rows"] == 5


class TestLoadTier0CoverageTable:
    def test_reads_csv_as_is(self, tmp_path):
        path = tmp_path / "coverage.csv"
        pd.DataFrame({"governing_form": ["__ALL__"], "coverage_pct": [39.2]}).to_csv(path, index=False)
        out = load_tier0_coverage_table(path)
        assert out.iloc[0]["coverage_pct"] == 39.2


class TestMatchQualityTable:
    def test_no_labels_gives_empty_frame_not_crash(self, tmp_path):
        result = match_quality_table(
            labels_path=tmp_path / "nonexistent_labels.csv",
            scores_path=tmp_path / "nonexistent_scores.parquet",
        )
        assert len(result) == 0

    def test_real_synthetic_labels_produce_a_curve(self, tmp_path):
        from pathlib import Path

        fixtures = Path(__file__).parent.parent / "fixtures"
        labels_path = fixtures / "synthetic_gold_labels.csv"
        scores_csv = fixtures / "synthetic_candidate_scores.csv"
        scores_parquet = tmp_path / "scores.parquet"
        pd.read_csv(scores_csv).to_parquet(scores_parquet, index=False)

        result = match_quality_table(labels_path=labels_path, scores_path=scores_parquet)
        assert len(result) > 0
        assert "precision" in result.columns


class TestReliabilitySummary:
    def test_no_labels_gives_zero_pairs_not_crash(self, tmp_path):
        result = reliability_summary(
            labels_path=tmp_path / "nonexistent_labels.csv",
            scores_path=tmp_path / "nonexistent_scores.parquet",
        )
        assert result["n_pairs"] == 0
        assert result["verdict"] == "no labels yet"

    def test_perfect_agreement_reports_trustworthy(self, tmp_path):
        # Two reliability pairs across two DIFFERENT categories: a single
        # category with n=1 makes pe=1 and kappa mathematically undefined
        # (0/0) even at 100% raw agreement -- a real Cohen's-kappa
        # degenerate case, not something to work around here.
        labels_path = tmp_path / "labels.csv"
        scores_path = tmp_path / "scores.parquet"
        pd.DataFrame(
            {
                "pair_id": ["p1", "p2", "p3", "p4"],
                "label": ["match", "match", "non_match", "non_match"],
                "confidence": [3, 3, 3, 3],
                "note": ["", "", "", ""],
                "labeller": ["alex"] * 4,
                "labelled_at": ["t"] * 4,
                "seconds_spent": [1, 1, 1, 1],
            }
        ).to_csv(labels_path, index=False)
        pd.DataFrame(
            {
                "pair_id": ["p1", "p2", "p3", "p4"],
                "stratum": ["A", "A", "A", "A"],
                "sample_weight": [1.0, 1.0, 1.0, 1.0],
                "reliability_duplicate_of": [None, "p1", None, "p3"],
            }
        ).to_parquet(scores_path, index=False)

        result = reliability_summary(labels_path=labels_path, scores_path=scores_path)
        assert result["n_pairs"] == 2
        assert result["kappa"] == pytest.approx(1.0)
        assert result["verdict"] == "trustworthy"
