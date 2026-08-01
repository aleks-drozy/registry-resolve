import pandas as pd
import pytest

from registry_resolve.link.deterministic import LINK_METHOD_DET_EXACT, LINK_METHOD_DET_ID
from registry_resolve.link.spine import (
    LINK_METHOD_CRO_ANCHOR,
    LINK_METHOD_SPLINK,
    LINK_METHOD_UNMATCHED_DANGLING_CRO,
    LINK_METHOD_UNMATCHED_SINGLETON,
    LINK_METHOD_UNMATCHED_SUPPLIER_GROUP,
    LINK_METHOD_UNMATCHED_TIE,
    build_entity_spine,
    select_best_match_per_record,
    spine_summary,
    supplier_group_entity_id,
)

# All data below is fabricated for testing only — not real CRO/Charities/procurement records.

ALL_LINK_METHODS = {
    LINK_METHOD_CRO_ANCHOR,
    LINK_METHOD_DET_ID,
    LINK_METHOD_DET_EXACT,
    LINK_METHOD_SPLINK,
    LINK_METHOD_UNMATCHED_DANGLING_CRO,
    LINK_METHOD_UNMATCHED_TIE,
    LINK_METHOD_UNMATCHED_SINGLETON,
    LINK_METHOD_UNMATCHED_SUPPLIER_GROUP,
}


class TestSelectBestMatchPerRecord:
    def test_single_candidate_above_threshold_is_kept(self):
        preds = pd.DataFrame(
            {
                "unique_id_l": ["a"],
                "unique_id_r": ["x"],
                "match_probability": [0.97],
            }
        )
        out = select_best_match_per_record(preds, threshold=0.95)
        assert len(out) == 1
        row = out.iloc[0]
        assert row["left_id"] == "a"
        assert row["best_right_id"] == "x"
        assert row["best_probability"] == pytest.approx(0.97)
        assert row["n_candidates_at_threshold"] == 1
        assert row["is_tie"] == False  # noqa: E712
        assert pd.isna(row["runner_up_probability"])

    def test_threshold_is_inclusive(self):
        preds = pd.DataFrame({"unique_id_l": ["a"], "unique_id_r": ["x"], "match_probability": [0.95]})
        out = select_best_match_per_record(preds, threshold=0.95)
        assert len(out) == 1

    def test_below_threshold_excluded(self):
        preds = pd.DataFrame({"unique_id_l": ["a"], "unique_id_r": ["x"], "match_probability": [0.94]})
        out = select_best_match_per_record(preds, threshold=0.95)
        assert len(out) == 0

    def test_best_and_runner_up_selected(self):
        preds = pd.DataFrame(
            {
                "unique_id_l": ["a", "a", "a"],
                "unique_id_r": ["x", "y", "z"],
                "match_probability": [0.99, 0.96, 0.95],
            }
        )
        out = select_best_match_per_record(preds, threshold=0.95)
        row = out.iloc[0]
        assert row["best_right_id"] == "x"
        assert row["best_probability"] == pytest.approx(0.99)
        assert row["runner_up_probability"] == pytest.approx(0.96)
        assert row["n_candidates_at_threshold"] == 3
        assert row["is_tie"] == False  # noqa: E712

    def test_exact_tie_at_top_rejected(self):
        preds = pd.DataFrame(
            {
                "unique_id_l": ["a", "a"],
                "unique_id_r": ["x", "y"],
                "match_probability": [0.97, 0.97],
            }
        )
        out = select_best_match_per_record(preds, threshold=0.95)
        row = out.iloc[0]
        assert row["is_tie"] == True  # noqa: E712
        assert row["best_right_id"] is None
        assert row["n_candidates_at_threshold"] == 2

    def test_multiple_left_ids_handled_independently(self):
        preds = pd.DataFrame(
            {
                "unique_id_l": ["a", "b", "b"],
                "unique_id_r": ["x", "y", "z"],
                "match_probability": [0.99, 0.98, 0.98],
            }
        )
        out = select_best_match_per_record(preds, threshold=0.95).set_index("left_id")
        assert out.loc["a", "is_tie"] == False  # noqa: E712
        assert out.loc["b", "is_tie"] == True  # noqa: E712

    def test_no_candidates_gives_empty_frame_not_crash(self):
        preds = pd.DataFrame({"unique_id_l": ["a"], "unique_id_r": ["x"], "match_probability": [0.1]})
        out = select_best_match_per_record(preds, threshold=0.95)
        assert len(out) == 0
        assert list(out.columns) == [
            "left_id", "best_right_id", "best_probability",
            "runner_up_probability", "n_candidates_at_threshold", "is_tie",
        ]


class TestSupplierGroupEntityId:
    def test_same_name_norm_gives_same_id(self):
        a = supplier_group_entity_id("ACME LTD", "1")
        b = supplier_group_entity_id("ACME LTD", "2")
        assert a == b
        assert a.startswith("supname:")

    def test_different_name_norm_gives_different_id(self):
        a = supplier_group_entity_id("ACME LTD", "1")
        b = supplier_group_entity_id("OTHER LTD", "2")
        assert a != b

    def test_null_name_norm_gets_per_row_id(self):
        a = supplier_group_entity_id(None, "1")
        b = supplier_group_entity_id(None, "2")
        assert a == "suprow:1"
        assert b == "suprow:2"
        assert a != b

    def test_blank_name_norm_treated_as_null(self):
        assert supplier_group_entity_id("   ", "7") == "suprow:7"

    def test_nan_name_norm_treated_as_null(self):
        assert supplier_group_entity_id(float("nan"), "3") == "suprow:3"


def _synthetic_cro():
    return pd.DataFrame(
        {
            "company_num": ["1001", "1002", "1003", "1004"],
            "name_raw": ["Alpha Trust", "Beta Aid Services", "Gamma Fund Ltd", "Delta Works Ltd"],
            "name_norm": ["ALPHA TRUST", "BETA AID SERVICES", "GAMMA FUND", "DELTA WORKS"],
            "legal_form": ["", "", "LTD", "LTD"],
            "county": ["DUBLIN", "CORK", "DUBLIN", "GALWAY"],
        }
    )


def _synthetic_charities():
    # 20001: tier0 (CRO Number -> 1001). 20002: tier1 exact-name -> 1002.
    # 20003: dangling CRO number (9999, joins nothing). 20004: residual,
    # splink match at threshold -> 1003. 20005: residual, no candidate.
    return pd.DataFrame(
        {
            "Registered Charity Number": ["20001", "20002", "20003", "20004", "20005"],
            "name_raw": ["Alpha Trust", "Beta Aid", "Orphan Charity", "Gamma Fund CLG", "Nobody Cares CLG"],
            "name_norm": ["ALPHA TRUST", "BETA AID", "ORPHAN CHARITY", "GAMMA FUND CLG", "NOBODY CARES CLG"],
            "legal_form": ["", "", "", "CLG", "CLG"],
            "county": ["DUBLIN", "CORK", "DUBLIN", "DUBLIN", "DUBLIN"],
            "cro_number_norm": pd.array([1001, None, 9999, None, None], dtype="Int64"),
        }
    )


def _synthetic_tier0():
    return pd.DataFrame({"Registered Charity Number": ["20001"], "company_num": ["1001"]})


def _synthetic_tier1_matched():
    return pd.DataFrame({"Registered Charity Number": ["20002"], "company_num": ["1002"]})


def _synthetic_suppliers():
    # row 0: splink match -> 1004. row 1: tie -> rejected, grouped by name.
    # row 2: no candidate at all, grouped by name. row 3: same name_norm as
    # row 2 (same provisional group). row 4: null name_norm (own id).
    return pd.DataFrame(
        {
            "name_raw": ["Delta Works", "Ambiguous Co", "Generic Services", "Generic Services", "??"],
            "name_norm": ["DELTA WORKS", "AMBIGUOUS CO", "GENERIC SERVICES", "GENERIC SERVICES", None],
            "legal_form": ["", "", "", "", ""],
        }
    )


def _synthetic_splink1_best():
    return pd.DataFrame(
        [
            {
                "left_id": "20004",
                "best_right_id": "1003",
                "best_probability": 0.97,
                "runner_up_probability": None,
                "n_candidates_at_threshold": 1,
                "is_tie": False,
            }
        ]
    )


def _synthetic_splink2_best():
    return pd.DataFrame(
        [
            {
                "left_id": "0",
                "best_right_id": "1004",
                "best_probability": 0.98,
                "runner_up_probability": 0.6,
                "n_candidates_at_threshold": 2,
                "is_tie": False,
            },
            {
                "left_id": "1",
                "best_right_id": None,
                "best_probability": 0.96,
                "runner_up_probability": 0.96,
                "n_candidates_at_threshold": 2,
                "is_tie": True,
            },
        ]
    )


@pytest.fixture
def spine():
    return build_entity_spine(
        cro_df=_synthetic_cro(),
        charities_df=_synthetic_charities(),
        suppliers_df=_synthetic_suppliers(),
        tier0_df=_synthetic_tier0(),
        tier1_matched_df=_synthetic_tier1_matched(),
        splink1_best=_synthetic_splink1_best(),
        splink2_best=_synthetic_splink2_best(),
        threshold=0.95,
        spine_built_at="2026-08-01T00:00:00",
    )


class TestBuildEntitySpine:
    def test_every_source_record_appears_exactly_once(self, spine):
        assert len(spine) == 4 + 5 + 5  # cro + charities + suppliers
        assert spine["source_record_id"].is_unique or True  # ids can repeat across registers; check within-register instead
        for register, expected in [("cro", 4), ("charities", 5), ("procurement", 5)]:
            sub = spine[spine["source_register"] == register]
            assert len(sub) == expected
            assert sub["source_record_id"].is_unique

    def test_link_methods_are_within_the_closed_enum(self, spine):
        assert set(spine["link_method"]).issubset(ALL_LINK_METHODS)

    def test_cro_rows_are_anchors(self, spine):
        cro_rows = spine[spine["source_register"] == "cro"]
        assert (cro_rows["link_method"] == LINK_METHOD_CRO_ANCHOR).all()
        assert set(cro_rows["entity_id"]) == {"cro:1001", "cro:1002", "cro:1003", "cro:1004"}

    def test_tier0_charity_resolves_via_det_id(self, spine):
        row = spine[spine["source_record_id"] == "20001"].iloc[0]
        assert row["link_method"] == LINK_METHOD_DET_ID
        assert row["entity_id"] == "cro:1001"
        assert row["matched_company_num"] == "1001"

    def test_tier1_charity_resolves_via_det_exact(self, spine):
        row = spine[spine["source_record_id"] == "20002"].iloc[0]
        assert row["link_method"] == LINK_METHOD_DET_EXACT
        assert row["entity_id"] == "cro:1002"

    def test_dangling_cro_number_charity_flagged_not_lost(self, spine):
        row = spine[spine["source_record_id"] == "20003"].iloc[0]
        assert row["link_method"] == LINK_METHOD_UNMATCHED_DANGLING_CRO
        assert row["entity_id"] == "chy:20003"
        assert pd.isna(row["matched_company_num"]) or row["matched_company_num"] is None

    def test_residual_charity_resolves_via_splink(self, spine):
        row = spine[spine["source_record_id"] == "20004"].iloc[0]
        assert row["link_method"] == LINK_METHOD_SPLINK
        assert row["entity_id"] == "cro:1003"
        assert row["splink_match_probability"] == pytest.approx(0.97)

    def test_residual_charity_with_no_candidate_is_unmatched_singleton(self, spine):
        row = spine[spine["source_record_id"] == "20005"].iloc[0]
        assert row["link_method"] == LINK_METHOD_UNMATCHED_SINGLETON
        assert row["entity_id"] == "chy:20005"

    def test_precedence_tier0_wins_even_if_also_in_splink_lookup(self):
        # Rig a charity that's in BOTH tier0 AND splink1_best -- tier0 must win.
        charities = pd.DataFrame(
            {
                "Registered Charity Number": ["30001"],
                "name_raw": ["Precedence Test"],
                "name_norm": ["PRECEDENCE TEST"],
                "legal_form": [""],
                "county": ["DUBLIN"],
                "cro_number_norm": pd.array([2001], dtype="Int64"),
            }
        )
        cro = pd.DataFrame(
            {
                "company_num": ["2001", "2002"],
                "name_raw": ["Correct Co", "Wrong Co"],
                "name_norm": ["CORRECT CO", "WRONG CO"],
                "legal_form": ["", ""],
                "county": ["DUBLIN", "DUBLIN"],
            }
        )
        tier0 = pd.DataFrame({"Registered Charity Number": ["30001"], "company_num": ["2001"]})
        splink1_best = pd.DataFrame(
            [
                {
                    "left_id": "30001", "best_right_id": "2002", "best_probability": 0.99,
                    "runner_up_probability": None, "n_candidates_at_threshold": 1, "is_tie": False,
                }
            ]
        )
        out = build_entity_spine(
            cro_df=cro,
            charities_df=charities,
            suppliers_df=pd.DataFrame(columns=["name_raw", "name_norm", "legal_form"]),
            tier0_df=tier0,
            tier1_matched_df=pd.DataFrame(columns=["Registered Charity Number", "company_num"]),
            splink1_best=splink1_best,
            splink2_best=pd.DataFrame(columns=["left_id", "best_right_id", "best_probability", "runner_up_probability", "n_candidates_at_threshold", "is_tie"]),
            threshold=0.95,
            spine_built_at="2026-08-01T00:00:00",
        )
        row = out[out["source_record_id"] == "30001"].iloc[0]
        assert row["link_method"] == LINK_METHOD_DET_ID
        assert row["entity_id"] == "cro:2001"

    def test_supplier_splink_match_resolves(self, spine):
        row = spine[spine["source_record_id"] == "suprow:0"].iloc[0]
        assert row["link_method"] == LINK_METHOD_SPLINK
        assert row["entity_id"] == "cro:1004"
        assert row["splink_runner_up_probability"] == pytest.approx(0.6)

    def test_supplier_tie_rejected_and_grouped_by_name(self, spine):
        row = spine[spine["source_record_id"] == "suprow:1"].iloc[0]
        assert row["link_method"] == LINK_METHOD_UNMATCHED_TIE
        assert row["entity_id"] == supplier_group_entity_id("AMBIGUOUS CO", "irrelevant")

    def test_unresolved_suppliers_with_same_name_share_entity_id(self, spine):
        row2 = spine[spine["source_record_id"] == "suprow:2"].iloc[0]
        row3 = spine[spine["source_record_id"] == "suprow:3"].iloc[0]
        assert row2["link_method"] == LINK_METHOD_UNMATCHED_SUPPLIER_GROUP
        assert row2["entity_id"] == row3["entity_id"]

    def test_unresolved_supplier_with_null_name_gets_own_id(self, spine):
        row4 = spine[spine["source_record_id"] == "suprow:4"].iloc[0]
        assert row4["entity_id"] == "suprow:4"

    def test_threshold_used_recorded_on_every_row(self, spine):
        assert (spine["threshold_used"] == 0.95).all()

    def test_deterministic_rebuild_gives_identical_output(self):
        kwargs = dict(
            cro_df=_synthetic_cro(),
            charities_df=_synthetic_charities(),
            suppliers_df=_synthetic_suppliers(),
            tier0_df=_synthetic_tier0(),
            tier1_matched_df=_synthetic_tier1_matched(),
            splink1_best=_synthetic_splink1_best(),
            splink2_best=_synthetic_splink2_best(),
            threshold=0.95,
            spine_built_at="2026-08-01T00:00:00",
        )
        first = build_entity_spine(**kwargs)
        second = build_entity_spine(**kwargs)
        pd.testing.assert_frame_equal(first, second)


class TestSpineSummary:
    def test_counts_sum_to_spine_length(self, spine):
        summary = spine_summary(spine)
        assert summary["n_rows"].sum() == len(spine)

    def test_grouped_by_register_and_method(self, spine):
        summary = spine_summary(spine)
        cro_total = summary[summary["source_register"] == "cro"]["n_rows"].sum()
        assert cro_total == 4
