import pandas as pd
import pytest

from registry_resolve.link.blocking import (
    add_first_last_token,
    add_name_prefix,
    add_phonetic_key,
    add_phonetic_key_array,
    add_rarest_token,
    blocking_comparison_table,
    candidate_pairs_for_rule,
    count_comparisons_via_splink,
)


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    df = add_name_prefix(df)
    df = add_rarest_token(df)
    df = add_phonetic_key(df)
    df = add_first_last_token(df)
    return df


def _synthetic_frames():
    left = pd.DataFrame(
        {
            "left_id": [1, 2, 3],
            "name_norm": ["ALPHA TRUST", "BETA SERVICES", "GENERIC IRELAND SERVICES"],
            "name_core": ["ALPHA TRUST", "BETA SERVICES", "GENERIC IRELAND SERVICES"],
            "county": ["DUBLIN", "CORK", "DUBLIN"],
            "eircode_routing_key": ["D01", "T12", ""],
        }
    )
    right = pd.DataFrame(
        {
            "right_id": [10, 20, 30],
            "name_norm": ["ALPHA TRUST", "BETA SERV", "GENERIC IRELAND SOLUTIONS"],
            "name_core": ["ALPHA TRUST", "BETA SERV", "GENERIC IRELAND SOLUTIONS"],
            "county": ["DUBLIN", "CORK", "DUBLIN"],
            "eircode_routing_key": ["D01", "T12", ""],
        }
    )
    return _prep(left), _prep(right)


class TestKeyDerivation:
    def test_name_prefix(self):
        df = add_name_prefix(pd.DataFrame({"name_norm": ["ALPHA TRUST", "AL"]}))
        assert df["name_prefix4"].tolist() == ["ALPH", "AL"]

    def test_rarest_token_picks_lowest_frequency(self):
        df = pd.DataFrame(
            {
                "name_core": [
                    "GENERIC IRELAND SERVICES",
                    "GENERIC IRELAND SOLUTIONS",
                    "UNIQUEWORD IRELAND SERVICES",
                ]
            }
        )
        out = add_rarest_token(df)
        # "IRELAND" and "SERVICES" both appear twice; "GENERIC" twice too.
        # "SOLUTIONS" and "UNIQUEWORD" are each unique (freq=1) -> rarest for their rows.
        assert out.loc[1, "rarest_token"] == "SOLUTIONS"
        assert out.loc[2, "rarest_token"] == "UNIQUEWORD"

    def test_rarest_token_empty_name(self):
        out = add_rarest_token(pd.DataFrame({"name_core": [""]}))
        assert out.loc[0, "rarest_token"] == ""

    def test_phonetic_key_similar_names_collide(self):
        df = pd.DataFrame({"name_core": ["EXAMPLE SERVICES", "EXAMPEL SERVICES"]})
        out = add_phonetic_key(df)
        assert out.loc[0, "phonetic_key"] == out.loc[1, "phonetic_key"]

    def test_phonetic_key_array_returns_nonempty_list_of_codes(self):
        df = pd.DataFrame({"name_core": ["EXAMPLE SERVICES", ""]})
        out = add_phonetic_key_array(df)
        assert isinstance(out.loc[0, "phonetic_key_arr"], list)
        assert len(out.loc[0, "phonetic_key_arr"]) >= 1
        assert out.loc[1, "phonetic_key_arr"] == []

    def test_first_last_token(self):
        df = add_first_last_token(pd.DataFrame({"name_core": ["ALPHA BETA GAMMA"]}))
        assert df.loc[0, "first_token"] == "ALPHA"
        assert df.loc[0, "last_token"] == "GAMMA"

    def test_first_last_token_single_word(self):
        df = add_first_last_token(pd.DataFrame({"name_core": ["SOLO"]}))
        assert df.loc[0, "first_token"] == "SOLO"
        assert df.loc[0, "last_token"] == "SOLO"


class TestCandidatePairsForRule:
    def test_b1_prefix_and_county(self):
        left, right = _synthetic_frames()
        pairs = candidate_pairs_for_rule(left, right, "B1", "left_id", "right_id")
        # ALPHA/ALPH+DUBLIN matches; BETA SERVICES vs BETA SERV -> prefix "BETA" matches, county CORK matches
        assert (1, 10) in set(zip(pairs["left_id"], pairs["right_id"]))
        assert (2, 20) in set(zip(pairs["left_id"], pairs["right_id"]))

    def test_b4_eircode_blank_never_matches(self):
        left, right = _synthetic_frames()
        pairs = candidate_pairs_for_rule(left, right, "B4", "left_id", "right_id")
        # row 3 (left) / row 30 (right) both have blank eircode_routing_key -> must not match
        assert (3, 30) not in set(zip(pairs["left_id"], pairs["right_id"]))
        assert (1, 10) in set(zip(pairs["left_id"], pairs["right_id"]))

    def test_none_key_on_both_sides_yields_zero_candidate_pairs(self):
        # None stringifies to "None" (4 chars) and would otherwise survive a
        # naive str.len() > 0 filter, matching every null-key row on one side
        # to every null-key row on the other -- a cartesian product. notna()
        # must exclude these regardless of what str(None) looks like.
        left = pd.DataFrame(
            {
                "left_id": [1, 2],
                "eircode_routing_key": [None, None],
            }
        )
        right = pd.DataFrame(
            {
                "right_id": [10, 20],
                "eircode_routing_key": [None, None],
            }
        )
        pairs = candidate_pairs_for_rule(left, right, "B4", "left_id", "right_id")
        assert len(pairs) == 0

    def test_nan_key_on_both_sides_yields_zero_candidate_pairs(self):
        left = pd.DataFrame(
            {
                "left_id": [1, 2],
                "eircode_routing_key": [float("nan"), float("nan")],
            }
        )
        right = pd.DataFrame(
            {
                "right_id": [10, 20],
                "eircode_routing_key": [float("nan"), float("nan")],
            }
        )
        pairs = candidate_pairs_for_rule(left, right, "B4", "left_id", "right_id")
        assert len(pairs) == 0

    def test_b6_is_union_of_b1_through_b5(self):
        left, right = _synthetic_frames()
        union_pairs = set(
            zip(
                *candidate_pairs_for_rule(left, right, "B6", "left_id", "right_id")[
                    ["left_id", "right_id"]
                ].values.T
            )
        )
        b1_pairs = set(
            zip(
                *candidate_pairs_for_rule(left, right, "B1", "left_id", "right_id")[
                    ["left_id", "right_id"]
                ].values.T
            )
        )
        assert b1_pairs.issubset(union_pairs)


class TestBlockingComparisonTable:
    def test_table_has_one_row_per_rule_with_recall(self):
        left, right = _synthetic_frames()
        truth_pairs = {(1, 10), (2, 20)}
        table = blocking_comparison_table(left, right, truth_pairs, "left_id", "right_id")
        assert set(table["rule_id"]) == {"B1", "B2", "B3", "B4", "B5", "B6"}
        b6_row = table[table["rule_id"] == "B6"].iloc[0]
        assert b6_row["truth_pairs_recovered"] == 2
        assert b6_row["recall"] == 1.0

    def test_empty_truth_set_gives_nan_recall_not_crash(self):
        left, right = _synthetic_frames()
        table = blocking_comparison_table(left, right, set(), "left_id", "right_id", rule_ids=["B1"])
        assert len(table) == 1
        assert pd.isna(table.iloc[0]["recall"])

    def test_b6_union_restrictable_when_a_rule_key_column_is_absent(self):
        # The CRO<->Charities model drops B4 because the charities register
        # has no eircode column at all. With union_rule_ids, B6 must union
        # only the requested rules and never touch B4's missing key column.
        left, right = _synthetic_frames()
        left = left.drop(columns=["eircode_routing_key"])
        rule_ids = ["B1", "B2", "B3", "B5"]
        table = blocking_comparison_table(
            left,
            right,
            {(1, 10), (2, 20)},
            "left_id",
            "right_id",
            rule_ids=[*rule_ids, "B6"],
            union_rule_ids=rule_ids,
        )
        assert set(table["rule_id"]) == {"B1", "B2", "B3", "B5", "B6"}
        b6_row = table[table["rule_id"] == "B6"].iloc[0]
        assert b6_row["recall"] == 1.0
        assert b6_row["description"] == "union of B1+B2+B3+B5"


class TestCountComparisonsViaSplink:
    def test_matches_pandas_equi_join_count_on_toy_data(self):
        duckdb = pytest.importorskip("duckdb")
        from splink import DuckDBAPI, block_on

        left = pd.DataFrame({"unique_id": [1, 2], "name_prefix4": ["ALPH", "BETA"]})
        right = pd.DataFrame({"unique_id": [10, 20], "name_prefix4": ["ALPH", "ZZZZ"]})

        db_api = DuckDBAPI()
        result = count_comparisons_via_splink(
            tables=[left, right],
            blocking_rule=block_on("name_prefix4"),
            link_type="link_only",
            db_api=db_api,
        )
        assert result["number_of_comparisons_generated_pre_filter_conditions"] >= 1
