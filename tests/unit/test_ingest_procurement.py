import pytest

from registry_resolve.ingest.procurement import EXPECTED_COLUMNS, parse_procurement_csv

# A fabricated CSV shaped like the real Public_Procurement_Opendata_Dataset.csv
# header verified live 2026-07-30. Values are invented for testing only —
# not real procurement data. Mirrors the real quirks seen live: leading
# whitespace before supplier names, "trading as" inline, no supplier ID, and
# a cp1252 euro-sign column header.
_HEADER = ",".join(f'"{c}"' for c in EXPECTED_COLUMNS)

_ROW_SINGLE_SUPPLIER = ",".join(
    [
        "T001", "", "Test Authority", "Test Authority Ltd", "Owner A",
        "Test Contract", "2020-01-01", "2014/24/EU", "Open", "72000000",
        "IT services", "", "Services", "Services", "EU", "Open", "2020-02-01",
        "Lowest Price", "50000", "12", "", "Yes", "45000", "3", "1",
        '" Example Trading Co"', "1", "", "", "eTenders",
    ]
)
_ROW_MULTI_SUPPLIER_TRADING_AS = ",".join(
    [
        "T002", "", "Test Authority", "Test Authority Ltd", "Owner A",
        "Test Contract 2", "2021-06-01", "2014/24/EU", "Open", "72000000",
        "IT services", "", "Services", "Services", "EU", "Open", "2021-07-01",
        "Lowest Price", "80000", "24", "", "Yes", "78000", "5", "2",
        '" emagine Expertise Ltd trading as emagine; SAR Group"', "2", "", "", "eTenders",
    ]
)


def _synthetic_csv_bytes() -> bytes:
    text = "\n".join([_HEADER, _ROW_SINGLE_SUPPLIER, _ROW_MULTI_SUPPLIER_TRADING_AS]) + "\n"
    text = text.replace("Test Authority", "Test Authority €")  # euro sign, cp1252 path
    return text.encode("cp1252")


def test_parse_procurement_csv_reads_expected_columns():
    df = parse_procurement_csv(_synthetic_csv_bytes())
    assert list(df.columns) == EXPECTED_COLUMNS
    assert len(df) == 2


def test_parse_procurement_csv_preserves_raw_supplier_text_for_later_normalisation():
    df = parse_procurement_csv(_synthetic_csv_bytes())
    raw = df.iloc[1]["Awarded Suppliers"]
    assert "trading as" in raw
    assert "emagine" in raw


def test_parse_procurement_csv_decodes_cp1252_euro_sign():
    df = parse_procurement_csv(_synthetic_csv_bytes())
    assert "€" in df.iloc[0]["Contracting Authority"]


def test_parse_procurement_csv_raises_clearly_on_schema_drift():
    bad_header = _HEADER.replace('"Awarded Suppliers"', '"Winning Suppliers"')
    text = "\n".join([bad_header, _ROW_SINGLE_SUPPLIER]) + "\n"
    with pytest.raises(ValueError, match="missing expected columns"):
        parse_procurement_csv(text.encode("cp1252"))
