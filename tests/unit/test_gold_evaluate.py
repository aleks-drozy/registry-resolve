from pathlib import Path

import pandas as pd
import pytest

from registry_resolve.gold.evaluate import (
    compute_precision_recall_at_threshold,
    load_labels,
    main,
    pr_curve,
    wilson_ci,
)

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"


class TestLoadLabels:
    def test_missing_file_returns_empty_frame(self, tmp_path):
        df = load_labels(tmp_path / "does_not_exist.csv")
        assert len(df) == 0
        assert "pair_id" in df.columns

    def test_header_only_file_returns_empty_frame(self, tmp_path):
        header_only = tmp_path / "labels.csv"
        header_only.write_text(
            "pair_id,label,confidence,note,labeller,labelled_at,seconds_spent\n",
            encoding="utf-8",
        )
        df = load_labels(header_only)
        assert len(df) == 0

    def test_loads_synthetic_fixture(self):
        df = load_labels(FIXTURES_DIR / "synthetic_gold_labels.csv")
        assert len(df) == 10
        assert set(df["label"]) == {"match", "non_match", "unsure"}


class TestWilsonCI:
    def test_zero_n_returns_nan(self):
        low, high = wilson_ci(0, 0)
        assert low != low  # NaN check
        assert high != high

    def test_interval_contains_point_estimate(self):
        low, high = wilson_ci(8, 10)
        assert low <= 0.8 <= high

    def test_narrower_with_more_data_same_proportion(self):
        low_small, high_small = wilson_ci(8, 10)
        low_big, high_big = wilson_ci(80, 100)
        assert (high_big - low_big) < (high_small - low_small)


class TestComputePrecisionRecallAtThreshold:
    def test_matches_hand_computed_values_on_synthetic_fixture(self):
        labels = load_labels(FIXTURES_DIR / "synthetic_gold_labels.csv")
        scores = pd.read_csv(FIXTURES_DIR / "synthetic_candidate_scores.csv")
        result = compute_precision_recall_at_threshold(labels, scores, threshold=0.5)

        assert result["n_labelled"] == 10
        assert result["n_decided"] == 9  # excludes 1 unsure
        assert result["n_unsure"] == 1
        assert result["recall"] == pytest.approx(1.0)
        assert result["precision"] == pytest.approx(15 / 17, rel=1e-6)

    def test_unsure_never_silently_dropped_from_report(self):
        labels = load_labels(FIXTURES_DIR / "synthetic_gold_labels.csv")
        scores = pd.read_csv(FIXTURES_DIR / "synthetic_candidate_scores.csv")
        result = compute_precision_recall_at_threshold(labels, scores, threshold=0.5)
        assert result["n_unsure"] == 1

    def test_empty_labels_gives_nan_not_crash(self):
        empty_labels = pd.DataFrame(
            columns=["pair_id", "label", "confidence", "note", "labeller", "labelled_at", "seconds_spent"]
        )
        scores = pd.read_csv(FIXTURES_DIR / "synthetic_candidate_scores.csv")
        result = compute_precision_recall_at_threshold(empty_labels, scores, threshold=0.5)
        assert result["n_decided"] == 0
        assert result["precision"] != result["precision"]  # NaN


class TestPrCurve:
    def test_curve_has_one_row_per_threshold(self):
        labels = load_labels(FIXTURES_DIR / "synthetic_gold_labels.csv")
        scores = pd.read_csv(FIXTURES_DIR / "synthetic_candidate_scores.csv")
        curve = pr_curve(labels, scores, thresholds=[0.3, 0.5, 0.7])
        assert len(curve) == 3
        assert list(curve["threshold"]) == [0.3, 0.5, 0.7]


class TestMainExitsCleanlyWithNoLabels:
    def test_main_reports_zero_labels_and_exits_0(self, tmp_path, capsys):
        empty_labels_path = tmp_path / "labels.csv"
        empty_labels_path.write_text(
            "pair_id,label,confidence,note,labeller,labelled_at,seconds_spent\n",
            encoding="utf-8",
        )
        exit_code = main(["--labels", str(empty_labels_path), "--scores", str(tmp_path / "scores.parquet")])
        captured = capsys.readouterr()
        assert exit_code == 0
        assert "0 labels found" in captured.out

    def test_main_with_missing_labels_file_also_exits_cleanly(self, tmp_path, capsys):
        exit_code = main(
            [
                "--labels",
                str(tmp_path / "nonexistent_labels.csv"),
                "--scores",
                str(tmp_path / "scores.parquet"),
            ]
        )
        captured = capsys.readouterr()
        assert exit_code == 0
        assert "0 labels found" in captured.out

    def test_main_runs_end_to_end_on_synthetic_fixture(self, tmp_path, capsys):
        scores_df = pd.read_csv(FIXTURES_DIR / "synthetic_candidate_scores.csv")
        scores_parquet = tmp_path / "scores.parquet"
        scores_df.to_parquet(scores_parquet, index=False)

        exit_code = main(
            [
                "--labels",
                str(FIXTURES_DIR / "synthetic_gold_labels.csv"),
                "--scores",
                str(scores_parquet),
            ]
        )
        captured = capsys.readouterr()
        assert exit_code == 0
        assert "under-claim precision" in captured.out  # n_decided=9 < 300 warning
