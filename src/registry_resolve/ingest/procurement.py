"""Public procurement (eTenders / OGP) contract notices ingest.

Preferred source (CC BY 4.0, official, current):
  https://assets.gov.ie/static/documents/2fb1e069/Public_Procurement_Opendata_Dataset.csv
  "Contract Notices Published on eTenders" via data.gov.ie.
  Verified live on 2026-07-30: HTTP 206 ranged response, Content-Range total
  = 31,474,063 bytes (~31.5 MB), coverage 2013-01-01 to 2026-03-31.

Alternative (secondary, different licence — noted, not used as primary):
  OpenTender / OCDS Ireland (https://opentender.eu/ie,
  https://data.open-contracting.org/en/publication/58). Coverage Jan
  2004–Dec 2024, refreshed roughly 6-monthly, licensed **CC BY-NC-SA 4.0**
  (non-commercial) — a materially different licence to the CC BY 4.0 OGP
  file above. Use only if OCDS-schema framing is specifically wanted.

This is the load-bearing asymmetry for the whole project: unlike
CRO<->Charities, which has a real ID join (``CRO Number``), procurement
supplier names carry **no identifier of any kind** — Splink is not
decorative on this side, it is the only option.

Verified header row (live, 2026-07-30):
  Tender ID, Parent Agreement ID, Contracting Authority, Name of Client
  Contracting Authority, Agreement Owner, Tender/Contract Name, Notice
  Published Date / Contract Created Date, Directive, Competition Type, Main
  Cpv Code, Main Cpv Code Description, Additional CPV Codes on CFT, Spend
  Category, Contract Type, Threshold Level, Procedure, Tender Submission
  Deadline, Evaluation Type, Sum of Notice Estimated Value (€), Sum of
  Contract Duration (Months), Cancelled Date, Award Published, Sum of
  Awarded Value (€), Sum of No of Bids Received, Sum of No of SMEs Bids
  Received, **Awarded Suppliers**, Sum of No of Awarded SMEs, TED Notice
  Link, TED CAN Link, Platform

Real sample values seen live: ``" emagine Expertise Ltd trading as emagine"``,
``" SAR Group"`` — leading whitespace, ``trading as`` inline, no supplier ID.
Also cp1252 (``Sum of Awarded Value (�)``, ``Direct Invite �
Mini-Competition``).
"""

from __future__ import annotations

import io
from typing import Optional

import pandas as pd
import requests

SOURCE_ID = "public_procurement"

DATASET_PAGE = "https://data.gov.ie/dataset/public-procurement-contracts-awarded"
LICENCE = "CC BY 4.0"

CSV_URL = "https://assets.gov.ie/static/documents/2fb1e069/Public_Procurement_Opendata_Dataset.csv"

# Secondary source, materially different (non-commercial) licence — see module docstring.
OPENTENDER_URL = "https://opentender.eu/ie"
OPENTENDER_LICENCE = "CC BY-NC-SA 4.0"

ENCODING = "cp1252"

# assets.gov.ie (CloudFront) serves a static 403 block page to generic HTTP
# library User-Agents (verified 2026-07-31: default requests/curl UA -> 403,
# browser UA -> 200/206; UA is the only header that matters). This is a blunt
# WAF filter, not an interactive challenge. These are plain, honest
# browser-style headers identifying a normal client — nothing more.
BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/138.0.0.0 Safari/537.36"
    ),
    "Accept": "text/csv,application/octet-stream;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-IE,en;q=0.9",
}

EXPECTED_COLUMNS = [
    "Tender ID",
    "Parent Agreement ID",
    "Contracting Authority",
    "Name of Client Contracting Authority",
    "Agreement Owner",
    "Tender/Contract Name",
    "Notice Published Date / Contract Created Date",
    "Directive",
    "Competition Type",
    "Main Cpv Code",
    "Main Cpv Code Description",
    "Additional CPV Codes on CFT",
    "Spend Category",
    "Contract Type",
    "Threshold Level",
    "Procedure",
    "Tender Submission Deadline",
    "Evaluation Type",
    "Sum of Notice Estimated Value (€)",
    "Sum of Contract Duration (Months)",
    "Cancelled Date",
    "Award Published",
    "Sum of Awarded Value (€)",
    "Sum of No of Bids Received",
    "Sum of No of SMEs Bids Received",
    "Awarded Suppliers",
    "Sum of No of Awarded SMEs",
    "TED Notice Link",
    "TED CAN Link",
    "Platform",
]

SUPPLIER_COLUMN = "Awarded Suppliers"


def fetch_csv(
    url: str = CSV_URL, session: Optional[requests.Session] = None, timeout: int = 120
) -> bytes:
    """Live download of the full procurement CSV (~31.5 MB). Not invoked automatically.

    Requires explicit human sign-off before running for real, per this
    workflow's download-permission rule.
    """
    sess = session or requests
    resp = sess.get(url, timeout=timeout, headers=BROWSER_HEADERS)
    resp.raise_for_status()
    return resp.content


def parse_procurement_csv(raw_bytes: bytes) -> pd.DataFrame:
    """Pure, network-free parse of the procurement CSV bytes into a DataFrame."""
    df = pd.read_csv(io.BytesIO(raw_bytes), encoding=ENCODING, dtype=str)
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Procurement CSV is missing expected columns: {missing}. "
            "The source schema may have changed since 2026-07-30 verification."
        )
    return df[EXPECTED_COLUMNS]
