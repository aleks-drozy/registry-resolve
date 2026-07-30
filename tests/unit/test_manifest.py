from pathlib import Path

from registry_resolve.ingest.manifest import (
    ManifestEntry,
    append_manifest_entry,
    load_manifest,
    sha256_of_bytes,
    sha256_of_file,
)


def test_sha256_of_bytes_is_deterministic():
    data = b"hello world"
    assert sha256_of_bytes(data) == sha256_of_bytes(b"hello world")
    assert sha256_of_bytes(data) != sha256_of_bytes(b"hello worlds")


def test_sha256_of_file_matches_sha256_of_bytes(tmp_path: Path):
    data = b"some file content \x00 bytes"
    f = tmp_path / "sample.bin"
    f.write_bytes(data)
    assert sha256_of_file(f) == sha256_of_bytes(data)


def test_load_manifest_missing_file_returns_empty_list(tmp_path: Path):
    assert load_manifest(tmp_path / "nope.json") == []


def test_append_manifest_entry_creates_file_and_is_append_only(tmp_path: Path):
    manifest_path = tmp_path / "manifest.json"
    entry1 = ManifestEntry(
        source="cro_companies",
        url="https://opendata.cro.ie/api/3/action/datastore_search",
        retrieved_at="2026-07-30T10:00:00+00:00",
        sha256="a" * 64,
        row_count=821162,
        licence="CC BY 4.0",
        snapshot_date=None,
        notes="via CKAN datastore API",
    )
    entries = append_manifest_entry(entry1, manifest_path)
    assert len(entries) == 1
    assert entries[0]["source"] == "cro_companies"

    entry2 = ManifestEntry(
        source="charities_register",
        url="https://www.charitiesregulator.ie/media/d52jwriz/register-of-charities.csv",
        retrieved_at="2026-07-30T10:05:00+00:00",
        sha256="b" * 64,
        row_count=11000,
        licence="CC BY 4.0",
        snapshot_date="2026-06-07",
    )
    entries = append_manifest_entry(entry2, manifest_path)

    assert len(entries) == 2
    # first entry preserved untouched
    assert entries[0]["source"] == "cro_companies"
    assert entries[0]["sha256"] == "a" * 64
    assert entries[1]["source"] == "charities_register"

    reloaded = load_manifest(manifest_path)
    assert reloaded == entries
