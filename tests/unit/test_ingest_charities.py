import pandas as pd
import pytest

from registry_resolve.ingest.charities import (
    EXPECTED_COLUMNS,
    normalise_cro_number,
    parse_register_csv,
)

# A fabricated CSV shaped exactly like the real register-of-charities.csv
# structure verified live on 2026-07-30: one preamble line, then the real
# header, then data rows. Names/RCNs/addresses below are invented for
# testing only — not real charity data. Includes a fada (accented char) to
# exercise the cp1252 encoding path, matching the verified "C\x93irdeas"
# mis-decode trap.
_HEADER = (
    "Registered Charity Number,Registered Charity Name,Also Known As,Status,"
    "Charity Classification: Primary [Secondary (Sub)],Primary Address,"
    "Also Operates In,Governing Form,CRO Number,Country Established,"
    "Charitable Purpose,Charitable Objects,Trustees (Start Date)"
)
_ROW_WITH_CRO = (
    '20076061,"Test Cairdeas CLG","","Registered",'
    '"Social Services","1 Test Road, Dublin, Co. Dublin","","CLG - Company Limited by Guarantee",'
    '"420194","Ireland","Testing purposes","Testing objects","Jane Doe (2020-01-01)"'
)
_ROW_WITHOUT_CRO = (
    '20076062,"Test Trust","","Registered",'
    '"Education","2 Test Road, Cork, Co. Cork","","Unincorporated Association",'
    '"","Ireland","Testing purposes","Testing objects","John Smith (2019-01-01)"'
)


def _synthetic_csv_bytes() -> bytes:
    preamble = "Effective Date ,Sunday 7 June 2026,,,,,,,,,,,\n"
    body = "\n".join([_HEADER, _ROW_WITH_CRO, _ROW_WITHOUT_CRO])
    text = preamble + body + "\n"
    # Encode with cp1252 including a fada, so a wrong encoding assumption
    # (e.g. reading as utf-8) would corrupt or fail the test, matching the
    # real-world trap documented in the module.
    text = text.replace("Cairdeas", "Cáirdeas")  # á
    return text.encode("cp1252")


def test_parse_register_csv_skips_preamble_and_reads_header():
    df = parse_register_csv(_synthetic_csv_bytes())
    assert list(df.columns) == [c for c in EXPECTED_COLUMNS if c != "Trustees (Start Date)"]
    assert len(df) == 2


def test_parse_register_csv_decodes_cp1252_fada_correctly():
    df = parse_register_csv(_synthetic_csv_bytes())
    name = df.iloc[0]["Registered Charity Name"]
    assert "Cáirdeas" in name


def test_parse_register_csv_drops_trustee_column_by_default():
    df = parse_register_csv(_synthetic_csv_bytes())
    assert "Trustees (Start Date)" not in df.columns


def test_parse_register_csv_can_include_trustees_when_explicitly_asked():
    df = parse_register_csv(_synthetic_csv_bytes(), include_trustees=True)
    assert "Trustees (Start Date)" in df.columns
    assert df.iloc[0]["Trustees (Start Date)"] == "Jane Doe (2020-01-01)"


def test_parse_register_csv_raises_clearly_on_schema_drift():
    bad_header = _HEADER.replace("CRO Number", "Company Number")
    text = "Effective Date ,Sunday 7 June 2026\n" + bad_header + "\n" + _ROW_WITH_CRO
    with pytest.raises(ValueError, match="missing expected columns"):
        parse_register_csv(text.encode("cp1252"))


def test_normalise_cro_number_strips_and_casts_valid_values():
    s = pd.Series([" 420194 ", "12345"])
    out = normalise_cro_number(s)
    assert out.tolist() == [420194, 12345]
    assert str(out.dtype) == "Int64"


def test_normalise_cro_number_blank_or_nonnumeric_becomes_na():
    s = pd.Series(["", "N/A", "420194"])
    out = normalise_cro_number(s)
    assert pd.isna(out.iloc[0])
    assert pd.isna(out.iloc[1])
    assert out.iloc[2] == 420194


def test_parse_register_csv_end_to_end_cro_number_join_key():
    df = parse_register_csv(_synthetic_csv_bytes())
    cro_numbers = normalise_cro_number(df["CRO Number"])
    assert cro_numbers.tolist()[0] == 420194
    assert pd.isna(cro_numbers.tolist()[1])
