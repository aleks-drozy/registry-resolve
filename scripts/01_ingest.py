#!/usr/bin/env python
"""Run the live ingest for all three sources and write provenance + parquet.

THIS SCRIPT DOWNLOADS REAL DATA FROM THE INTERNET. It is not run
automatically by anything in this repo or by any CI. Per this project's
"no downloads without explicit sign-off" rule, run it yourself, deliberately,
when you're ready:

    python scripts/01_ingest.py --source all --i-understand-this-downloads-real-data

What it does, per source:

  cro          Pages the CKAN datastore_search API (verified working
               2026-07-30, ~821k rows -> this is slow, expect it to take a
               while; there is no progress bar beyond log lines). The bulk
               zip alternative (see ingest/cro.py) returned 403 on HEAD as
               of 2026-07-30 and was never GET-tested -- if you want to try
               it instead, do so manually and adapt this script; it is not
               wired up here by default specifically because it is
               unverified.
  charities    Downloads register-of-charities.csv (~10MB+, CC BY 4.0).
  procurement  Downloads Public_Procurement_Opendata_Dataset.csv (~31.5MB,
               CC BY 4.0).

Every run appends one entry to data/raw/manifest.json with the exact URL,
sha256, row count, licence, and retrieval timestamp -- provenance is a
deliverable, not housekeeping.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from registry_resolve.ingest import cro, charities, procurement
from registry_resolve.ingest.manifest import (
    ManifestEntry,
    append_manifest_entry,
    sha256_of_bytes,
    utc_now_iso,
)

DATA_INTERIM = Path("data/interim")
MANIFEST_PATH = Path("data/raw/manifest.json")


def ingest_cro(max_records: int | None = None) -> None:
    print(f"[cro] paging CKAN datastore_search (resource_id={cro.RESOURCE_ID})...")
    records = list(cro.fetch_all_records(max_records=max_records))
    df = cro.records_to_dataframe(records)
    print(f"[cro] fetched {len(df)} rows")

    out_path = DATA_INTERIM / "cro_companies.parquet"
    DATA_INTERIM.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    # sha256 over the concatenated raw JSON records is not meaningful for a
    # paginated API in the way it is for a single file download; we hash the
    # written parquet instead and note the API nature explicitly.
    raw_bytes = out_path.read_bytes()
    append_manifest_entry(
        ManifestEntry(
            source=cro.SOURCE_ID,
            url=cro.CKAN_SEARCH_URL,
            retrieved_at=utc_now_iso(),
            sha256=sha256_of_bytes(raw_bytes),
            row_count=len(df),
            licence=cro.LICENCE,
            notes=(
                "Fetched via paginated CKAN datastore_search API, not the bulk zip "
                "(bulk zip HEAD returned 403 on 2026-07-30, GET never tested). "
                "sha256 is of the written parquet output, not a single downloaded file."
            ),
        ),
        MANIFEST_PATH,
    )
    print(f"[cro] wrote {out_path}, manifest updated")


def ingest_charities() -> None:
    print(f"[charities] downloading {charities.CSV_URL} ...")
    raw = charities.fetch_register_csv()
    df = charities.parse_register_csv(raw, include_trustees=False)
    print(f"[charities] parsed {len(df)} rows (trustee names dropped -- GDPR)")

    out_path = DATA_INTERIM / "charities_register.parquet"
    DATA_INTERIM.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    append_manifest_entry(
        ManifestEntry(
            source=charities.SOURCE_ID,
            url=charities.CSV_URL,
            retrieved_at=utc_now_iso(),
            sha256=sha256_of_bytes(raw),
            row_count=len(df),
            licence=charities.LICENCE,
            snapshot_date=None,  # read the "Effective Date" preamble line and fill in manually
            notes="Trustee names column dropped before writing parquet (GDPR data minimisation).",
        ),
        MANIFEST_PATH,
    )
    print(f"[charities] wrote {out_path}, manifest updated")


def ingest_procurement() -> None:
    print(f"[procurement] downloading {procurement.CSV_URL} ...")
    raw = procurement.fetch_csv()
    df = procurement.parse_procurement_csv(raw)
    print(f"[procurement] parsed {len(df)} rows")

    out_path = DATA_INTERIM / "procurement_awards.parquet"
    DATA_INTERIM.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    append_manifest_entry(
        ManifestEntry(
            source=procurement.SOURCE_ID,
            url=procurement.CSV_URL,
            retrieved_at=utc_now_iso(),
            sha256=sha256_of_bytes(raw),
            row_count=len(df),
            licence=procurement.LICENCE,
            notes="Coverage per data.gov.ie as of 2026-07-30 verification: 2013-01-01 to 2026-03-31.",
        ),
        MANIFEST_PATH,
    )
    print(f"[procurement] wrote {out_path}, manifest updated")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        choices=["cro", "charities", "procurement", "all"],
        default="all",
    )
    parser.add_argument(
        "--cro-max-records",
        type=int,
        default=None,
        help="Cap CRO records fetched (for a quick smoke run instead of the full ~821k).",
    )
    parser.add_argument(
        "--i-understand-this-downloads-real-data",
        action="store_true",
        help="Required flag: confirms you are deliberately downloading real data.",
    )
    args = parser.parse_args()

    if not args.i_understand_this_downloads_real_data:
        print(
            "Refusing to run: pass --i-understand-this-downloads-real-data to confirm "
            "you intend to download real data from opendata.cro.ie / "
            "charitiesregulator.ie / assets.gov.ie."
        )
        return 1

    if args.source in ("cro", "all"):
        ingest_cro(max_records=args.cro_max_records)
    if args.source in ("charities", "all"):
        ingest_charities()
    if args.source in ("procurement", "all"):
        ingest_procurement()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
