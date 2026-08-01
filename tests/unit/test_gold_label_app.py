import pandas as pd
import pytest

from registry_resolve.gold.label_app import (
    LABELS_COLUMNS,
    append_label_row,
    build_label_row,
    diff_fields,
    get_unlabelled_queue,
    load_existing_labels,
    validate_label_row,
)


def _synthetic_candidates() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pair_id": ["pair_0001", "pair_0002", "pair_0003"],
            "left_name_raw": ["Alpha Trust CLG", "Beta Aid", "Gamma Fund"],
            "right_name_raw": ["Alpha Trust CLG", "Beta Aid Services", "Gamma Fund"],
            "left_legal_form": ["CLG", "", "CLG"],
            "right_legal_form": ["CLG", "", "CLG"],
            "left_address": ["1 Test St", "2 Test St", "3 Test St"],
            "right_address": ["1 Test St", "9 Different St", "3 Test St"],
            "left_name_norm": ["ALPHA TRUST", "BETA AID", "GAMMA FUND"],
            "right_name_norm": ["ALPHA TRUST", "BETA AID SERVICES", "GAMMA FUND"],
        }
    )


class TestLoadExistingLabels:
    def test_missing_file_gives_empty_frame(self, tmp_path):
        df = load_existing_labels(tmp_path / "nope.csv")
        assert len(df) == 0
        assert list(df.columns) == LABELS_COLUMNS


class TestGetUnlabelledQueue:
    def test_no_labels_yet_returns_all_candidates_in_order(self):
        candidates = _synthetic_candidates()
        empty_labels = pd.DataFrame(columns=LABELS_COLUMNS)
        queue = get_unlabelled_queue(candidates, empty_labels)
        assert queue["pair_id"].tolist() == ["pair_0001", "pair_0002", "pair_0003"]

    def test_already_labelled_pairs_excluded_preserving_order(self):
        candidates = _synthetic_candidates()
        labels = pd.DataFrame({"pair_id": ["pair_0002"], **{c: [""] for c in LABELS_COLUMNS if c != "pair_id"}})
        queue = get_unlabelled_queue(candidates, labels)
        assert queue["pair_id"].tolist() == ["pair_0001", "pair_0003"]

    def test_all_labelled_gives_empty_queue(self):
        candidates = _synthetic_candidates()
        labels = pd.DataFrame(
            {"pair_id": candidates["pair_id"], **{c: [""] * 3 for c in LABELS_COLUMNS if c != "pair_id"}}
        )
        queue = get_unlabelled_queue(candidates, labels)
        assert len(queue) == 0


class TestDiffFields:
    def test_identical_fields_not_flagged(self):
        candidates = _synthetic_candidates()
        diffs = diff_fields(candidates.iloc[0])
        assert diffs["left_name_raw__right_name_raw"] is False
        assert diffs["left_address__right_address"] is False

    def test_differing_fields_flagged(self):
        candidates = _synthetic_candidates()
        diffs = diff_fields(candidates.iloc[1])
        assert diffs["left_name_raw__right_name_raw"] is True
        assert diffs["left_address__right_address"] is True

    def test_case_insensitive_comparison(self):
        row = pd.Series({"left_name_raw": "alpha trust", "right_name_raw": "ALPHA TRUST"})
        diffs = diff_fields(row, field_pairs=[("left_name_raw", "right_name_raw")])
        assert diffs["left_name_raw__right_name_raw"] is False


class TestValidateLabelRow:
    def test_valid_row_no_errors(self):
        row = {"pair_id": "pair_0001", "label": "match", "confidence": 3}
        assert validate_label_row(row) == []

    def test_missing_pair_id_flagged(self):
        errors = validate_label_row({"label": "match", "confidence": 2})
        assert any("pair_id" in e for e in errors)

    def test_invalid_label_flagged(self):
        errors = validate_label_row({"pair_id": "p1", "label": "maybe", "confidence": 2})
        assert any("label" in e for e in errors)

    def test_invalid_confidence_flagged(self):
        errors = validate_label_row({"pair_id": "p1", "label": "match", "confidence": 5})
        assert any("confidence" in e for e in errors)


class TestBuildLabelRow:
    def test_computes_seconds_spent(self):
        import time

        started = time.time() - 12.3
        row = build_label_row("pair_0001", "match", 3, "note here", "alex", started)
        assert row["seconds_spent"] == pytest.approx(12.3, abs=0.5)
        assert row["pair_id"] == "pair_0001"
        assert row["label"] == "match"


class TestAppendLabelRow:
    def test_creates_file_with_header_on_first_write(self, tmp_path):
        labels_path = tmp_path / "labels.csv"
        row = {"pair_id": "pair_0001", "label": "match", "confidence": 3, "note": "", "labeller": "alex", "labelled_at": "2026-08-01T00:00:00", "seconds_spent": 10}
        append_label_row(row, labels_path)

        df = pd.read_csv(labels_path)
        assert list(df.columns) == LABELS_COLUMNS
        assert len(df) == 1

    def test_second_write_appends_not_overwrites(self, tmp_path):
        labels_path = tmp_path / "labels.csv"
        row1 = {"pair_id": "pair_0001", "label": "match", "confidence": 3, "note": "", "labeller": "alex", "labelled_at": "t1", "seconds_spent": 10}
        row2 = {"pair_id": "pair_0002", "label": "non_match", "confidence": 2, "note": "", "labeller": "alex", "labelled_at": "t2", "seconds_spent": 8}
        append_label_row(row1, labels_path)
        append_label_row(row2, labels_path)

        df = pd.read_csv(labels_path)
        assert len(df) == 2
        assert df["pair_id"].tolist() == ["pair_0001", "pair_0002"]

    def test_invalid_row_raises_and_does_not_write(self, tmp_path):
        labels_path = tmp_path / "labels.csv"
        bad_row = {"pair_id": "", "label": "maybe", "confidence": 3}
        with pytest.raises(ValueError):
            append_label_row(bad_row, labels_path)
        assert not labels_path.exists()

    def test_formula_leading_note_is_defused(self, tmp_path):
        # CSV formula injection: a note starting with =/+/-/@ becomes a
        # live formula if labels.csv is opened in Excel. Must be quoted.
        labels_path = tmp_path / "labels.csv"
        row = {
            "pair_id": "pair_0001", "label": "match", "confidence": 3,
            "note": "=HYPERLINK(\"http://evil\",\"click\")",
            "labeller": "alex", "labelled_at": "t", "seconds_spent": 1,
        }
        append_label_row(row, labels_path)
        df = pd.read_csv(labels_path)
        assert df.iloc[0]["note"].startswith("'=")

    def test_ordinary_note_untouched(self, tmp_path):
        labels_path = tmp_path / "labels.csv"
        row = {
            "pair_id": "pair_0001", "label": "match", "confidence": 3,
            "note": "different county, matched on name only",
            "labeller": "alex", "labelled_at": "t", "seconds_spent": 1,
        }
        append_label_row(row, labels_path)
        df = pd.read_csv(labels_path)
        assert df.iloc[0]["note"] == "different county, matched on name only"
