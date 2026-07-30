import pandas as pd

from registry_resolve.normalise.suppliers import (
    build_supplier_variants,
    detect_delimiter,
    explode_suppliers,
)


class TestDetectDelimiter:
    def test_semicolon_dominant(self):
        values = ["A Ltd; B Ltd", "C Ltd; D Ltd; E Ltd", "F Ltd"]
        assert detect_delimiter(values) == ";"

    def test_comma_dominant_when_no_semicolons(self):
        values = ["A Ltd, B Ltd", "C Ltd, D Ltd", "E Ltd"]
        assert detect_delimiter(values, candidates=(";", ",")) == ","

    def test_single_supplier_only_defaults_safely(self):
        values = ["Example Ltd", " Another Ltd trading as Another"]
        # no delimiter present in any value -> falls back to first candidate
        assert detect_delimiter(values) == ";"

    def test_empty_input(self):
        assert detect_delimiter([]) == ";"

    def test_ignores_blank_and_non_string_values(self):
        values = ["A Ltd; B Ltd", None, "", float("nan")]
        assert detect_delimiter(values) == ";"


class TestExplodeSuppliers:
    def test_splits_multi_supplier_cell(self):
        df = pd.DataFrame(
            {
                "Tender ID": ["T001", "T002"],
                "Awarded Suppliers": [" A Ltd; B Ltd", " C Ltd"],
            }
        )
        out = explode_suppliers(df, "Awarded Suppliers", ";", id_columns=["Tender ID"])
        assert len(out) == 3
        assert out["supplier_name_raw"].tolist() == ["A Ltd", "B Ltd", "C Ltd"]
        # both fragments of T001 trace back to the same source row
        t001_rows = out[out["Tender ID"] == "T001"]
        assert t001_rows["source_row"].nunique() == 1

    def test_drops_blank_fragments(self):
        df = pd.DataFrame({"Awarded Suppliers": ["A Ltd; ; B Ltd"]})
        out = explode_suppliers(df, "Awarded Suppliers", ";")
        assert out["supplier_name_raw"].tolist() == ["A Ltd", "B Ltd"]

    def test_handles_missing_values(self):
        df = pd.DataFrame({"Awarded Suppliers": [None, "A Ltd"]})
        out = explode_suppliers(df, "Awarded Suppliers", ";")
        assert out["supplier_name_raw"].tolist() == ["A Ltd"]


class TestBuildSupplierVariants:
    def test_trading_as_present(self):
        out = build_supplier_variants(" emagine Expertise Ltd trading as emagine")
        assert out["legal_name_variant"] == "emagine Expertise Ltd"
        assert out["trading_name_variant"] == "emagine"

    def test_no_trading_as(self):
        out = build_supplier_variants(" SAR Group")
        assert out["legal_name_variant"] == "SAR Group"
        assert out["trading_name_variant"] is None
