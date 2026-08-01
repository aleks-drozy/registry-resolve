from pathlib import Path

import pandas as pd
import pytest

from registry_resolve.gold.evaluate import (
    cohens_kappa,
    compute_precision_recall_at_threshold,
    describe_kappa,
    load_labels,
    main,
    pr_curve,
    reliability_duplicate_pairs,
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


class TestReliabilityDuplicatePairs:
    def test_joins_original_and_duplicate_labels(self):
        labels = pd.DataFrame(
            {
                "pair_id": ["pair_0001", "pair_0002", "pair_0003", "pair_0004"],
                "label": ["match", "match", "non_match", "unsure"],
            }
        )
        scores = pd.DataFrame(
            {
                "pair_id": ["pair_0001", "pair_0002", "pair_0003", "pair_0004"],
                "reliability_duplicate_of": [None, "pair_0001", None, "pair_0003"],
            }
        )
        pairs = reliability_duplicate_pairs(labels, scores)
        assert len(pairs) == 2
        assert set(pairs["duplicate_pair_id"]) == {"pair_0002", "pair_0004"}
        row = pairs[pairs["duplicate_pair_id"] == "pair_0002"].iloc[0]
        assert row["original_label"] == "match"
        assert row["duplicate_label"] == "match"

    def test_missing_reliability_column_returns_empty_frame(self):
        labels = pd.DataFrame({"pair_id": ["pair_0001"], "label": ["match"]})
        scores = pd.DataFrame({"pair_id": ["pair_0001"]})
        pairs = reliability_duplicate_pairs(labels, scores)
        assert len(pairs) == 0
        assert list(pairs.columns) == [
            "original_pair_id",
            "duplicate_pair_id",
            "original_label",
            "duplicate_label",
        ]

    def test_duplicate_still_unlabelled_is_excluded_not_crashed(self):
        # Planted duplicate exists in the sample but hasn't been reached in
        # the labelling queue yet -- must not fabricate a pairing for it.
        labels = pd.DataFrame({"pair_id": ["pair_0001"], "label": ["match"]})
        scores = pd.DataFrame(
            {
                "pair_id": ["pair_0001", "pair_0002"],
                "reliability_duplicate_of": [None, "pair_0001"],
            }
        )
        pairs = reliability_duplicate_pairs(labels, scores)
        assert len(pairs) == 0


class TestCohensKappa:
    def test_perfect_agreement_gives_kappa_one(self):
        pairs = pd.DataFrame(
            {
                "original_label": ["match", "non_match", "non_match", "unsure"],
                "duplicate_label": ["match", "non_match", "non_match", "unsure"],
            }
        )
        result = cohens_kappa(pairs)
        assert result["po"] == pytest.approx(1.0)
        assert result["kappa"] == pytest.approx(1.0)

    def test_no_pairs_returns_nan_not_crash(self):
        pairs = pd.DataFrame(columns=["original_label", "duplicate_label"])
        result = cohens_kappa(pairs)
        assert result["n_pairs"] == 0
        assert result["kappa"] != result["kappa"]  # NaN

    def test_disagreement_lowers_kappa_below_full_agreement(self):
        pairs = pd.DataFrame(
            {
                "original_label": ["match", "non_match", "non_match", "non_match"],
                "duplicate_label": ["non_match", "non_match", "non_match", "non_match"],
            }
        )
        result = cohens_kappa(pairs)
        assert result["po"] == pytest.approx(0.75)
        assert result["kappa"] < 1.0


class TestDescribeKappa:
    def test_bands_ordered_correctly(self):
        assert describe_kappa(0.95) == "trustworthy"
        assert describe_kappa(0.80) == "trustworthy"
        assert describe_kappa(0.79) == "borderline -- re-check disagreements before citing this"
        assert describe_kappa(0.60) == "borderline -- re-check disagreements before citing this"
        assert describe_kappa(0.59) == "not trustworthy -- do not cite precision/recall from this sample yet"
        assert describe_kappa(-0.2) == "not trustworthy -- do not cite precision/recall from this sample yet"

    def test_nan_reported_as_undefined(self):
        assert "undefined" in describe_kappa(float("nan"))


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


class TestMainReliabilitySection:
    def _write(self, tmp_path, labels_df, scores_df):
        labels_path = tmp_path / "labels.csv"
        scores_path = tmp_path / "scores.parquet"
        labels_df.to_csv(labels_path, index=False)
        scores_df.to_parquet(scores_path, index=False)
        return labels_path, scores_path

    def test_prints_agreement_and_kappa_when_duplicates_present(self, tmp_path, capsys):
        labels_df = pd.DataFrame(
            {
                "pair_id": ["pair_0001", "pair_0002", "pair_0003", "pair_0004"],
                "label": ["match", "match", "non_match", "match"],
                "confidence": [3, 3, 3, 2],
                "note": ["", "", "", ""],
                "labeller": ["alex"] * 4,
                "labelled_at": ["t"] * 4,
                "seconds_spent": [1, 1, 1, 1],
            }
        )
        scores_df = pd.DataFrame(
            {
                "pair_id": ["pair_0001", "pair_0002", "pair_0003", "pair_0004"],
                "stratum": ["A", "A", "B", "B"],
                "sample_weight": [1.0, 1.0, 1.0, 1.0],
                "match_probability": [0.9, 0.9, 0.2, 0.2],
                # pair_0002 re-asks pair_0001 (agree); pair_0004 re-asks
                # pair_0003 (disagree: non_match vs match).
                "reliability_duplicate_of": [None, "pair_0001", None, "pair_0003"],
            }
        )
        labels_path, scores_path = self._write(tmp_path, labels_df, scores_df)

        exit_code = main(["--labels", str(labels_path), "--scores", str(scores_path)])
        captured = capsys.readouterr()

        assert exit_code == 0
        assert "Reliability check (2 planted re-ask pairs)" in captured.out
        assert "1/2 agree (50.0%)" in captured.out
        assert "kappa" in captured.out.lower()
        assert "Disagreements" in captured.out
        assert "pair_0003" in captured.out and "pair_0004" in captured.out

    def test_missing_reliability_column_reports_none_found_not_crash(self, tmp_path, capsys):
        labels_df = pd.DataFrame(
            {
                "pair_id": ["pair_0001"],
                "label": ["match"],
                "confidence": [3],
                "note": [""],
                "labeller": ["alex"],
                "labelled_at": ["t"],
                "seconds_spent": [1],
            }
        )
        scores_df = pd.DataFrame(
            {
                "pair_id": ["pair_0001"],
                "stratum": ["A"],
                "sample_weight": [1.0],
                "match_probability": [0.9],
            }
        )
        labels_path, scores_path = self._write(tmp_path, labels_df, scores_df)

        exit_code = main(["--labels", str(labels_path), "--scores", str(scores_path)])
        captured = capsys.readouterr()

        assert exit_code == 0
        assert "no usable planted duplicate pairs" in captured.out.lower()
