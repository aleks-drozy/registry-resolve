"""CRO (Companies Registration Office) Company Records ingest.

Source portal: https://opendata.cro.ie/dataset/companies
(mirrored at https://data.gov.ie/dataset/companies)
Licence: CC BY 4.0. Portal-stated update frequency: daily. Flagged as an EU
high-value dataset under Regulation (EU) 2023/138.

Two access paths were checked live on 2026-07-30 (see the project plan /
KNOWN_ISSUES for the full verification trail):

1. Bulk zip download (``BULK_ZIP_URL``). A HEAD request against it returned
   HTTP 403 with an XML error body. A full GET was deliberately NOT attempted
   — file downloads require explicit human sign-off in this workflow, and a
   403 on HEAD is a signal, not a green light. Whoever runs this ingest for
   real must confirm a GET works (a browser-like User-Agent may be required)
   before relying on this path.
2. CKAN datastore search API (``CKAN_SEARCH_URL``). Verified working on
   2026-07-30: ``datastore_search`` with ``limit=2`` returned
   ``success=True`` and ``total=821162``. This is the default path
   implemented here because it is confirmed to work; it is slow for the full
   table (paginated JSON for ~821k rows) but reliable.

This module intentionally separates network I/O (``fetch_*``) from parsing
(``records_to_dataframe``) so the parsing/shaping logic can be unit tested
without hitting the network.
"""

from __future__ import annotations

import time
from typing import Iterable, Iterator, Optional

import pandas as pd
import requests

SOURCE_ID = "cro_companies"

DATASET_PAGE = "https://opendata.cro.ie/dataset/companies"
LICENCE = "CC BY 4.0"

BULK_ZIP_URL = (
    "https://opendata.cro.ie/dataset/bf6f837d-0946-4c14-9a99-82cd6980c121/"
    "resource/3fef41bc-b8f4-4b10-8434-ce51c29b1bba/download/companies.csv.zip"
)

RESOURCE_ID = "3fef41bc-b8f4-4b10-8434-ce51c29b1bba"
CKAN_SEARCH_URL = "https://opendata.cro.ie/api/3/action/datastore_search"

# Confirmed live on 2026-07-30 via datastore_search(limit=2).
EXPECTED_FIELDS = [
    "_id",
    "company_num",
    "company_name",
    "company_status_code",
    "company_status",
    "company_type_code",
    "company_type",
    "company_reg_date",
    "last_ar_date",
    "company_address_1",
    "company_address_2",
    "company_address_3",
    "company_address_4",
    "comp_dissolved_date",
    "nard",
    "last_accounts_date",
    "company_status_date",
    "nace_v2_code",
    "eircode",
    "company_name_eff_date",
    "company_type_eff_date",
    "princ_object_code",
]


def fetch_page(
    resource_id: str = RESOURCE_ID,
    limit: int = 1000,
    offset: int = 0,
    session: Optional[requests.Session] = None,
    timeout: int = 30,
) -> dict:
    """Fetch one page of records from the CKAN datastore_search API.

    This performs a live network call. It is not invoked automatically by
    anything in this repo — a human (or an explicitly invoked CLI/script)
    must call it, per the project's "no downloads without sign-off" rule.
    """
    sess = session or requests
    resp = sess.get(
        CKAN_SEARCH_URL,
        params={"resource_id": resource_id, "limit": limit, "offset": offset},
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    if not payload.get("success"):
        raise RuntimeError(f"CKAN datastore_search reported failure: {payload}")
    return payload["result"]


def fetch_all_records(
    resource_id: str = RESOURCE_ID,
    page_size: int = 1000,
    max_records: Optional[int] = None,
    sleep_between_pages: float = 0.2,
    session: Optional[requests.Session] = None,
) -> Iterator[dict]:
    """Page through the full CKAN datastore, yielding one record dict at a time.

    Live network call — see ``fetch_page``. For the full table (~821,162
    rows as of 2026-07-30) this is slow; that tradeoff, and the untested
    bulk-zip alternative, must be resolved by whoever runs this for real
    (see module docstring).
    """
    offset = 0
    fetched = 0
    while True:
        result = fetch_page(
            resource_id=resource_id, limit=page_size, offset=offset, session=session
        )
        records = result.get("records", [])
        if not records:
            return
        for rec in records:
            yield rec
            fetched += 1
            if max_records is not None and fetched >= max_records:
                return
        offset += len(records)
        if sleep_between_pages:
            time.sleep(sleep_between_pages)


def records_to_dataframe(records: Iterable[dict]) -> pd.DataFrame:
    """Pure, network-free shaping of CKAN records into a DataFrame.

    Ensures every expected field is present as a column (missing fields
    become NaN) and drops CKAN's internal ``_id`` cursor column, which is
    not part of the CRO schema itself.
    """
    df = pd.DataFrame(list(records))
    for col in EXPECTED_FIELDS:
        if col not in df.columns:
            df[col] = pd.NA
    df = df[EXPECTED_FIELDS]
    df = df.drop(columns=["_id"])
    return df
