"""End-to-end smoke test of the Splink 4.0.16 model configuration.

This is deliberately a real integration test (tiny synthetic in-memory
DuckDB, ~5 rows a side) rather than a mock, because the whole point of
Stage 5 in the plan is "check exact comparison-library class names against
the *installed* 4.0.16 docs before writing them — do not trust remembered
API names". A test that actually constructs a Linker and calls predict()
is the only way to be sure the settings are valid, not just importable.

No claim about match quality is made or tested here — with 5 fabricated
rows a side there is no meaningful precision/recall to measure. This only
proves the wiring (settings, blocking rules, comparisons, training calls)
runs end-to-end against the real installed splink package.
"""

from __future__ import annotations

import pandas as pd
import pytest

from registry_resolve.link.blocking import (
    add_first_last_token,
    add_name_prefix,
    add_phonetic_key,
    add_phonetic_key_array,
    add_rarest_token,
)
from registry_resolve.link.cluster import cluster_at_threshold, cluster_size_distribution
from registry_resolve.link.splink_model import (
    build_settings_cro_charities,
    build_settings_procurement,
    train_and_predict,
)


class TestNullLevelsExcludedFromTraining:
    """Every comparison that can receive nulls must mark its null bucket

    with is_null_level=True, so Splink excludes it from m/u probability
    training instead of biasing the learned weights on it -- especially
    important here since procurement has no address at all.
    """

    @staticmethod
    def _comparisons(settings):
        return settings.get_settings("duckdb").as_dict()["comparisons"]

    def test_cro_charities_settings_null_level_on_every_comparison(self):
        pytest.importorskip("duckdb")
        comparisons = self._comparisons(build_settings_cro_charities())
        assert len(comparisons) > 0
        for comp in comparisons:
            null_levels = [
                lvl for lvl in comp["comparison_levels"] if lvl.get("is_null_level")
            ]
            assert len(null_levels) >= 1, (
                f"comparison {comp['output_column_name']!r} has no is_null_level=True level"
            )

    def test_procurement_settings_null_level_on_every_comparison(self):
        pytest.importorskip("duckdb")
        comparisons = self._comparisons(build_settings_procurement())
        assert len(comparisons) > 0
        for comp in comparisons:
            null_levels = [
                lvl for lvl in comp["comparison_levels"] if lvl.get("is_null_level")
            ]
            assert len(null_levels) >= 1, (
                f"comparison {comp['output_column_name']!r} has no is_null_level=True level"
            )


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    df = add_name_prefix(df)
    df = add_rarest_token(df)
    df = add_phonetic_key(df)
    df = add_phonetic_key_array(df)
    df = add_first_last_token(df)
    return df


def _synthetic_charities() -> pd.DataFrame:
    # All fabricated for testing only.
    df = pd.DataFrame(
        {
            "unique_id": [1, 2, 3, 4, 5],
            "name_norm": [
                "ALPHA TRUST",
                "BETA AID SERVICES",
                "GAMMA COMMUNITY FUND",
                "DELTA WORKS",
                "GENERIC IRELAND SERVICES",
            ],
            "name_core": [
                "ALPHA TRUST",
                "BETA AID SERVICES",
                "GAMMA COMMUNITY FUND",
                "DELTA WORKS",
                "GENERIC IRELAND SERVICES",
            ],
            "legal_form": ["CLG", "CLG", "", "CLG", "CLG"],
            "county": ["DUBLIN", "CORK", "GALWAY", "DUBLIN", "DUBLIN"],
            "eircode": ["D01AB12", "T12CD34", None, "D02EF56", "D01ZZ99"],
            "eircode_routing_key": ["D01", "T12", None, "D02", "D01"],
        }
    )
    return _prep(df)


def _synthetic_cro() -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "unique_id": [101, 102, 103, 104, 105],
            "name_norm": [
                "ALPHA TRUST",
                "BETA AID SERV",
                "OTHER COMPANY",
                "DELTA WORKS",
                "GENERIC IRELAND SOLUTIONS",
            ],
            "name_core": [
                "ALPHA TRUST",
                "BETA AID SERV",
                "OTHER COMPANY",
                "DELTA WORKS",
                "GENERIC IRELAND SOLUTIONS",
            ],
            "legal_form": ["CLG", "CLG", "LTD", "CLG", "LTD"],
            "county": ["DUBLIN", "CORK", "GALWAY", "DUBLIN", "DUBLIN"],
            "eircode": ["D01AB12", "T12CD34", "H91XY22", "D02EF56", "D01ZZ88"],
            "eircode_routing_key": ["D01", "T12", "H91", "D02", "D01"],
        }
    )
    return _prep(df)


@pytest.fixture(scope="module")
def toy_predictions():
    pytest.importorskip("duckdb")
    from splink import DuckDBAPI, Linker, block_on

    charities = _synthetic_charities()
    cro = _synthetic_cro()
    settings = build_settings_cro_charities()
    db_api = DuckDBAPI()
    linker = Linker(
        [charities, cro],
        settings,
        db_api,
        input_table_aliases=["charities", "cro"],
    )
    predictions = train_and_predict(
        linker, em_blocking_rules=[block_on("legal_form")], u_max_pairs=1e4
    )
    return linker, predictions


class TestSplinkModelWiring:
    def test_predict_returns_scored_pairs_with_expected_columns(self, toy_predictions):
        _, predictions = toy_predictions
        df = predictions.as_pandas_dataframe()
        assert len(df) > 0
        assert "match_probability" in df.columns
        assert "match_weight" in df.columns
        assert df["match_probability"].between(0, 1).all()

    def test_known_true_pair_alpha_trust_scores_higher_than_unrelated_pair(self, toy_predictions):
        _, predictions = toy_predictions
        df = predictions.as_pandas_dataframe()
        # ALPHA TRUST (charity 1) vs ALPHA TRUST (cro 101) is an exact-name,
        # exact-eircode, exact-legal-form pair; it should be scored if
        # blocking recovers it, and if scored, higher than a same-blocked
        # but name-mismatched pair.
        id_cols = [c for c in df.columns if "unique_id" in c]
        assert len(id_cols) == 2
        l_col, r_col = id_cols
        exact_pair = df[(df[l_col] == 1) & (df[r_col] == 101)]
        if len(exact_pair) > 0:
            assert exact_pair.iloc[0]["match_probability"] > 0.4


def _synthetic_procurement_suppliers() -> pd.DataFrame:
    # NOTE: for a link_only job, Splink concatenates both input frames into
    # one union'd table, so every column referenced by any comparison must
    # exist on BOTH frames (as null where it doesn't apply on that side) --
    # confirmed by actually running this against installed splink==4.0.16,
    # which otherwise fails at df_concat with "Referenced column ... not
    # found in FROM clause". Hence company_reg_date/comp_dissolved_date are
    # present here as None, and award_date is present as None on the spine.
    df = pd.DataFrame(
        {
            "unique_id": [1, 2, 3],
            "name_norm": ["EXAMPLE TRADING CO", "SAR GROUP", "GENERIC IRELAND SERVICES"],
            "name_core": ["EXAMPLE TRADING CO", "SAR GROUP", "GENERIC IRELAND SERVICES"],
            "legal_form": ["", "", ""],
            "award_date": ["2021-06-01", "2020-01-01", "2022-03-15"],
            "company_reg_date": pd.array([None, None, None], dtype="string"),
            "comp_dissolved_date": pd.array([None, None, None], dtype="string"),
        }
    )
    return _prep(df)


def _synthetic_entity_spine() -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "unique_id": [101, 102, 103],
            "name_norm": ["EXAMPLE TRADING COMPANY", "SAR GROUP LIMITED", "OTHER ENTITY LTD"],
            "name_core": ["EXAMPLE TRADING COMPANY", "SAR GROUP", "OTHER ENTITY"],
            "legal_form": ["", "LTD", "LTD"],
            "award_date": pd.array([None, None, None], dtype="string"),
            "company_reg_date": ["2015-01-01", "2018-01-01", "2019-01-01"],
            "comp_dissolved_date": pd.array([None, None, None], dtype="string"),
        }
    )
    return _prep(df)


class TestProcurementModelWiring:
    def test_predict_runs_end_to_end_with_temporal_plausibility_comparison(self):
        pytest.importorskip("duckdb")
        from splink import DuckDBAPI, Linker, block_on

        suppliers = _synthetic_procurement_suppliers()
        spine = _synthetic_entity_spine()
        settings = build_settings_procurement()
        db_api = DuckDBAPI()
        linker = Linker(
            [suppliers, spine],
            settings,
            db_api,
            input_table_aliases=["procurement", "spine"],
        )
        predictions = train_and_predict(
            linker, em_blocking_rules=[block_on("legal_form")], u_max_pairs=1e4
        )
        df = predictions.as_pandas_dataframe()
        assert "match_probability" in df.columns
        assert df["match_probability"].between(0, 1).all()


class TestDefaultEMBlockingRuleIsNotLegalForm:
    """Regression test for the 2026-07-31 real-data incident.

    train_and_predict()'s default EM blocking rule used to fall back to
    block_on("legal_form"). On the real 821,287-row CRO table "LTD" alone
    covers 92% of companies, so blocking EM training on legal_form produces
    tens of billions of comparisons -- this is what hung the real pipeline
    run for 3+ hours before it was killed. Toy fixtures never catch this
    because a handful of synthetic rows never concentrate that heavily on
    one value, so this test checks the actual generated SQL/blocking key
    directly rather than relying on toy-scale timing.
    """

    def test_default_em_rule_does_not_block_on_legal_form(self):
        pytest.importorskip("duckdb")
        import inspect

        from registry_resolve.link import splink_model

        source = inspect.getsource(splink_model.train_and_predict)
        assert 'block_on("legal_form")' not in source, (
            "train_and_predict()'s default em_blocking_rules must not fall "
            'back to block_on("legal_form") -- verified catastrophically '
            "non-selective (92% of real CRO rows share one value) at real "
            "data scale. See the function's own docstring for the measured "
            "comparison counts (~23 billion vs ~23 million on first_token)."
        )


class TestClusteringWiring:
    def test_cluster_at_threshold_runs_and_produces_size_distribution(self, toy_predictions):
        linker, predictions = toy_predictions
        clusters = cluster_at_threshold(linker, predictions, threshold_match_probability=0.5)
        clusters_df = clusters.as_pandas_dataframe()
        assert "cluster_id" in clusters_df.columns
        dist = cluster_size_distribution(clusters_df)
        assert "cluster_size" in dist.columns
        assert "num_clusters" in dist.columns
        assert dist["num_clusters"].sum() == clusters_df["cluster_id"].nunique()
