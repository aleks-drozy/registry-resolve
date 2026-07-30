from registry_resolve.ingest.cro import EXPECTED_FIELDS, records_to_dataframe


def _synthetic_record(**overrides) -> dict:
    """A fabricated record shaped like the real CKAN datastore_search payload
    (field names verified live 2026-07-30; values here are invented for
    testing only, not real CRO data)."""
    rec = {
        "_id": 1,
        "company_num": "123456",
        "company_name": "EXAMPLE SERVICES LIMITED",
        "company_status_code": "N",
        "company_status": "Normal",
        "company_type_code": "LTD",
        "company_type": "PRIVATE LIMITED COMPANY",
        "company_reg_date": "2010-01-15",
        "last_ar_date": "2025-01-15",
        "company_address_1": "1 EXAMPLE STREET",
        "company_address_2": "EXAMPLE TOWN",
        "company_address_3": "CO. EXAMPLE",
        "company_address_4": "",
        "comp_dissolved_date": "",
        "nard": "",
        "last_accounts_date": "2024-12-31",
        "company_status_date": "2010-01-15",
        "nace_v2_code": "6201",
        "eircode": "D01AB12",
        "company_name_eff_date": "2010-01-15",
        "company_type_eff_date": "2010-01-15",
        "princ_object_code": "6201",
    }
    rec.update(overrides)
    return rec


def test_records_to_dataframe_has_all_expected_fields_minus_ckan_cursor():
    records = [_synthetic_record(company_num="1"), _synthetic_record(company_num="2")]
    df = records_to_dataframe(records)

    assert list(df.columns) == [c for c in EXPECTED_FIELDS if c != "_id"]
    assert "_id" not in df.columns
    assert len(df) == 2
    assert df.iloc[0]["company_num"] == "1"
    assert df.iloc[1]["company_num"] == "2"


def test_records_to_dataframe_fills_missing_fields_with_na():
    # A record missing a field the CKAN API is expected to return.
    partial = _synthetic_record()
    del partial["eircode"]
    df = records_to_dataframe([partial])

    assert "eircode" in df.columns
    assert df.iloc[0]["eircode"] is None or (
        hasattr(df.iloc[0]["eircode"], "__class__")
    )
    assert df["eircode"].isna().all()


def test_records_to_dataframe_empty_input_produces_empty_frame_with_columns():
    df = records_to_dataframe([])
    assert list(df.columns) == [c for c in EXPECTED_FIELDS if c != "_id"]
    assert len(df) == 0
