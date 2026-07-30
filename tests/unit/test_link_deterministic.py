import pandas as pd

from registry_resolve.link.deterministic import (
    tier0_coverage_report,
    tier0_id_join,
    tier1_exact_name_join,
)

# All data below is fabricated for testing only — not real CRO/Charities records.


def _synthetic_charities():
    return pd.DataFrame(
        {
            "Registered Charity Number": ["20000001", "20000002", "20000003", "20000004"],
            "Registered Charity Name": ["Alpha Trust CLG", "Beta Aid CLG", "Gamma Fund", "Delta Works CLG"],
            "Governing Form": ["CLG", "CLG", "Unincorporated Association", "CLG"],
            "cro_number_norm": pd.array([111111, 222222, pd.NA, 444444], dtype="Int64"),
        }
    )


def _synthetic_cro():
    return pd.DataFrame(
        {
            "company_num": ["111111", "222222", "333333"],
            "company_name": ["ALPHA TRUST CLG", "BETA AID CLG", "OTHER COMPANY LTD"],
        }
    )


class TestTier0IdJoin:
    def test_joins_on_cro_number(self):
        result = tier0_id_join(_synthetic_charities(), _synthetic_cro())
        assert len(result) == 2
        assert set(result["Registered Charity Number"]) == {"20000001", "20000002"}
        assert (result["link_method"] == "det_id").all()
        assert (result["match_probability"] == 1.0).all()

    def test_charity_without_cro_number_excluded(self):
        result = tier0_id_join(_synthetic_charities(), _synthetic_cro())
        assert "20000003" not in set(result["Registered Charity Number"])

    def test_cro_company_with_no_charity_match_excluded(self):
        result = tier0_id_join(_synthetic_charities(), _synthetic_cro())
        assert "333333" not in set(result["company_num"])

    def test_delta_works_cro_number_has_no_cro_counterpart(self):
        # 444444 is not in the CRO frame at all -> not joined, not an error.
        result = tier0_id_join(_synthetic_charities(), _synthetic_cro())
        assert "20000004" not in set(result["Registered Charity Number"])


class TestTier0CoverageReport:
    def test_overall_and_per_governing_form_coverage(self):
        charities = _synthetic_charities()
        tier0 = tier0_id_join(charities, _synthetic_cro())
        report = tier0_coverage_report(charities, tier0)

        overall = report[report["governing_form"] == "__ALL__"].iloc[0]
        assert overall["total"] == 4
        assert overall["linked"] == 2
        assert overall["coverage_pct"] == 50.0

        clg_row = report[report["governing_form"] == "CLG"].iloc[0]
        assert clg_row["total"] == 3
        assert clg_row["linked"] == 2
        assert round(clg_row["coverage_pct"], 2) == round(2 / 3 * 100, 2)

        ua_row = report[report["governing_form"] == "Unincorporated Association"].iloc[0]
        assert ua_row["total"] == 1
        assert ua_row["linked"] == 0
        assert ua_row["coverage_pct"] == 0.0

    def test_empty_tier0_result_gives_zero_coverage(self):
        charities = _synthetic_charities()
        empty_tier0 = tier0_id_join(charities, pd.DataFrame({"company_num": []}))
        report = tier0_coverage_report(charities, empty_tier0)
        overall = report[report["governing_form"] == "__ALL__"].iloc[0]
        assert overall["linked"] == 0


class TestTier1ExactNameJoin:
    def test_unique_on_both_sides_is_matched(self):
        left = pd.DataFrame({"left_id": [1, 2], "name_norm": ["ALPHA TRUST", "BETA AID"]})
        right = pd.DataFrame({"right_id": [10, 20], "name_norm": ["ALPHA TRUST", "BETA AID"]})
        out = tier1_exact_name_join(left, right)
        assert len(out["matched"]) == 2
        assert (out["matched"]["link_method"] == "det_exact").all()
        assert len(out["ambiguous"]) == 0

    def test_ambiguous_collision_not_auto_matched(self):
        left = pd.DataFrame(
            {"left_id": [1, 2], "name_norm": ["GENERIC SERVICES", "GENERIC SERVICES"]}
        )
        right = pd.DataFrame({"right_id": [10], "name_norm": ["GENERIC SERVICES"]})
        out = tier1_exact_name_join(left, right)
        assert len(out["matched"]) == 0
        assert set(out["ambiguous"]["name_norm"]) == {"GENERIC SERVICES"}
        assert len(out["ambiguous"]) == 3  # 2 left rows + 1 right row

    def test_name_present_only_on_one_side_is_not_ambiguous_or_matched(self):
        left = pd.DataFrame({"left_id": [1], "name_norm": ["ONLY LEFT ENTITY"]})
        right = pd.DataFrame({"right_id": [10], "name_norm": ["SOMETHING ELSE"]})
        out = tier1_exact_name_join(left, right)
        assert len(out["matched"]) == 0
        assert len(out["ambiguous"]) == 0

    def test_mixed_unique_and_ambiguous(self):
        left = pd.DataFrame(
            {
                "left_id": [1, 2, 3],
                "name_norm": ["UNIQUE CO", "DUP CO", "DUP CO"],
            }
        )
        right = pd.DataFrame(
            {"right_id": [10, 11], "name_norm": ["UNIQUE CO", "DUP CO"]}
        )
        out = tier1_exact_name_join(left, right)
        assert out["matched"]["name_norm"].tolist() == ["UNIQUE CO"]
        assert set(out["ambiguous"]["name_norm"]) == {"DUP CO"}
