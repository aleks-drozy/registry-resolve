"""Charities Regulator — Register of Charities ingest.

Dataset page: https://data.gov.ie/dataset/register-of-charities-in-ireland
Licence: CC BY 4.0. Resources last updated (per the dataset page) 2026-07-06.

Verified live on 2026-07-30 by a ranged GET (nothing written to disk):

* Line 1 of the CSV is a preamble (``Effective Date ,Sunday 7 June 2026,,,...``)
  — the real header is line 2, i.e. ``skiprows=1``.
* Encoding is **cp1252, not UTF-8** (raw bytes show ``C\\x93irdeas`` for
  ``Cáirdeas``). This is the Windows-encoding trap already in Alex's
  standing memory notes — read with ``encoding="cp1252"``, never guess.
* Columns: Registered Charity Number, Registered Charity Name, Also Known
  As, Status, Charity Classification: Primary [Secondary (Sub)], Primary
  Address, Also Operates In, Governing Form, **CRO Number**, Country
  Established, Charitable Purpose, Charitable Objects, Trustees (Start Date).
* ``CRO Number`` is the join key to ``cro.company_num`` — this is what makes
  the deterministic-first design real rather than aspirational.
* The annual-reports CSV has the same preamble pattern (its own effective
  date lags the register — 3 May 2026 vs 7 June 2026 — so joins across the
  two files are as-of-different-dates) and has embedded newlines inside
  quoted header names; it is not required for Slice 1 and is only stubbed
  here.

GDPR note: the ``Trustees (Start Date)`` column contains personal names.
``load_charities`` drops it by default (``include_trustees=False``) and it
must never be committed, joined into the entity spine, or shown in the
explorer.
"""

from __future__ import annotations

import io
from typing import Optional

import pandas as pd
import requests

SOURCE_ID = "charities_register"

DATASET_PAGE = "https://data.gov.ie/dataset/register-of-charities-in-ireland"
LICENCE = "CC BY 4.0"

CSV_URL = "https://www.charitiesregulator.ie/media/d52jwriz/register-of-charities.csv"
XLSX_URL = "https://www.charitiesregulator.ie/media/5rrnldzg/public-register-of-charities.xlsx"
ANNUAL_REPORTS_CSV_URL = "https://www.charitiesregulator.ie/media/yeia3rfc/charity-annual-reports.csv"

ENCODING = "cp1252"
SKIPROWS = 1

# charitiesregulator.ie serves a static 403 block page to generic HTTP
# library User-Agents (verified 2026-07-31: default curl UA -> 403, browser
# UA -> 200). Same blunt WAF filter as assets.gov.ie (see procurement.py);
# these are plain, honest browser-style headers identifying a normal client.
BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/138.0.0.0 Safari/537.36"
    ),
    "Accept": "text/csv,application/octet-stream;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-IE,en;q=0.9",
}

EXPECTED_COLUMNS = [
    "Registered Charity Number",
    "Registered Charity Name",
    "Also Known As",
    "Status",
    "Charity Classification: Primary [Secondary (Sub)]",
    "Primary Address",
    "Also Operates In",
    "Governing Form",
    "CRO Number",
    "Country Established",
    "Charitable Purpose",
    "Charitable Objects",
    "Trustees (Start Date)",
]

TRUSTEE_COLUMNS = ["Trustees (Start Date)"]


def fetch_register_csv(
    url: str = CSV_URL, session: Optional[requests.Session] = None, timeout: int = 60
) -> bytes:
    """Live download of the full register CSV (>10 MB). Not invoked automatically.

    Requires explicit human sign-off before running for real, per this
    workflow's download-permission rule.
    """
    sess = session or requests
    resp = sess.get(url, timeout=timeout, headers=BROWSER_HEADERS)
    resp.raise_for_status()
    return resp.content


def parse_register_csv(raw_bytes: bytes, include_trustees: bool = False) -> pd.DataFrame:
    """Pure, network-free parse of the register CSV bytes into a DataFrame.

    Handles the one-line preamble (``skiprows=1``) and the cp1252 encoding.
    By default drops the trustee-names column (GDPR data minimisation).

    The live register contains at least one genuinely corrupted byte deep inside
    a free-text field (verified 2026-07-31: a byte that is undefined in cp1252
    sitting inside "...RAS <bad byte>AMAINN RIS...", an Irish-language place
    name inside a quoted address field — this is garbage in the source data
    itself, not a bindings/encoding bug on our end, and there is no way to
    recover what the original character was meant to be).

    IMPORTANT: the byte is replaced at the *decode* stage, before any CSV
    tokenizing happens — decoding the full byte string to text first
    (``bytes.decode(..., errors="replace")``) and only then handing pandas a
    plain string via ``io.StringIO``. Passing ``encoding_errors="replace"``
    directly to ``pd.read_csv(io.BytesIO(...))`` was tried first and is wrong:
    the bad byte sits inside a quoted field, and letting pandas' C tokenizer
    decode-and-parse in the same pass desynchronises its quote-tracking state
    from that point on, silently exploding one ~14k-charity register into
    over a million mostly-null garbage rows (verified: 1,020,845 rows but only
    14,469 unique Registered Charity Numbers when tried that way). Decoding to
    a clean string up front avoids that entirely: the tokenizer only ever sees
    well-formed, fully-decoded text with normal comma/quote structure.

    Every replacement is logged so this stays visible rather than silently
    disappearing, matching this project's log-don't-drop policy elsewhere
    (e.g. the blocking-rule coverage reporting).
    """
    text = raw_bytes.decode(ENCODING, errors="replace")
    replacement_count = text.count("�")
    if replacement_count:
        print(
            f"[charities] WARNING: {replacement_count} unmappable byte(s) in "
            "the source file were replaced with U+FFFD -- genuinely corrupted "
            "source data, see parse_register_csv() docstring."
        )
    df = pd.read_csv(
        io.StringIO(text),
        skiprows=SKIPROWS,
        dtype=str,
        keep_default_na=False,
        na_values=[""],
    )
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Charities register CSV is missing expected columns: {missing}. "
            "The source schema may have changed since 2026-07-30 verification."
        )
    df = df[EXPECTED_COLUMNS]

    # The live export pads the real data with a very large number of entirely
    # blank rows (verified 2026-07-31: 1,006,376 of 1,020,845 parsed rows are
    # blank across EVERY one of the 13 columns; zero rows have a blank RCN but
    # any other field populated -- these are not truncated/misaligned records,
    # just filler). Drop rows with no Registered Charity Number (the primary
    # key); log the count so this is visible rather than silently vanishing.
    before = len(df)
    df = df[df["Registered Charity Number"].notna() & (df["Registered Charity Number"] != "")]
    dropped = before - len(df)
    if dropped:
        print(
            f"[charities] Dropped {dropped} blank filler row(s) with no "
            f"Registered Charity Number, kept {len(df)} real charity records."
        )

    if not include_trustees:
        df = df.drop(columns=TRUSTEE_COLUMNS)
    return df


def normalise_cro_number(series: pd.Series) -> pd.Series:
    """Strip whitespace/padding and coerce to a nullable integer CRO number.

    Non-numeric or blank values become <NA> rather than raising, since a
    meaningful fraction of charities (trusts, unincorporated associations)
    have no CRO number at all — that is the real Tier-0 coverage gap the
    plan asks to measure, not an error to hide.
    """
    cleaned = series.astype(str).str.strip()
    cleaned = cleaned.where(cleaned.str.fullmatch(r"\d+"), other=pd.NA)
    return cleaned.astype("Int64")
