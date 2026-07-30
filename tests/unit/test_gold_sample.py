import numpy as np
import pandas as pd
import pytest

from registry_resolve.gold.sample import (
    DEFAULT_STRATUM_SIZES,
    add_reliability_duplicates,
    assign_pair_ids,
    build_labeller_facing_view,
    build_scores_view,
    flag_stratum_d_candidates,
    stratified_sample,
    write_label_artifacts,
)


def _synthetic_candidate_pool(n: int = 300, seed: int = 1) -> pd.DataFrame:
    """A fabricated candidate-pairs pool for testing only -- not real data."""
    rng = np.random.default_rng(seed)
    scores = rng.uniform(0, 1, size=n)
    left_core = [f"ENTITY {i % 50}" for i in range(n)]
    right_core = []
    left_form = []
    right_form = []
    left_county = []
    right_county = []
    for i in range(n):
        if i % 5 == 0:
            # legal-form-only difference -> stratum D eligible
            right_core.append(left_core[i])
            left_form.append("LTD")
            right_form.append("CLG")
        else:
            right_core.append(left_core[i] if i % 3 == 0 else f"OTHER {i}")
            left_form.append("LTD")
            right_form.append("LTD")
        left_county.append("DUBLIN")
        right_county.append("DUBLIN" if i % 7 != 0 else "CORK")

    df = pd.DataFrame(
        {
            "left_id": range(n),
            "right_id": range(1000, 1000 + n),
            "left_source": "charities",
            "right_source": "cro",
            "left_name_raw": left_core,
            "right_name_raw": right_core,
            "left_name_norm": left_core,
            "right_name_norm": right_core,
            "left_name_core": left_core,
            "right_name_core": right_core,
            "left_legal_form": left_form,
            "right_legal_form": right_form,
            "left_county": left_county,
            "right_county": right_county,
            "left_address": "1 Test St",
            "right_address": "1 Test St",
            "match_probability": scores,
            "match_weight": scores * 10,
        }
    )
    return assign_pair_ids(df)


class TestFlagStratumD:
    def test_legal_form_only_difference_detected(self):
        df = _synthetic_candidate_pool(n=100)
        flagged = flag_stratum_d_candidates(df)
        assert flagged["adversarial_legal_form_only_difference"].sum() > 0
        assert flagged["is_stratum_d_eligible"].sum() >= flagged[
            "adversarial_legal_form_only_difference"
        ].sum()

    def test_missing_optional_columns_handled_gracefully(self):
        # No award_date/company_reg_date -> temporal_conflict rule should
        # not raise, just contribute no hits.
        df = _synthetic_candidate_pool(n=20)
        flagged = flag_stratum_d_candidates(df)
        assert (flagged["adversarial_temporal_conflict"] == False).all()  # noqa: E712


class TestStratifiedSample:
    def test_returns_requested_total_and_no_duplicate_pairs(self):
        df = _synthetic_candidate_pool(n=400, seed=7)
        sizes = {"A": 5, "B": 5, "C": 5, "D": 5, "E": 5}
        sample = stratified_sample(df, stratum_sizes=sizes, seed=42)
        assert len(sample) == sum(sizes.values())
        assert sample["pair_id"].nunique() == len(sample)

    def test_each_stratum_present(self):
        df = _synthetic_candidate_pool(n=400, seed=7)
        sizes = {"A": 5, "B": 5, "C": 5, "D": 5, "E": 5}
        sample = stratified_sample(df, stratum_sizes=sizes, seed=42)
        assert set(sample["stratum"]) == {"A", "B", "C", "D", "E"}
        for s in ["A", "B", "C", "D", "E"]:
            assert (sample["stratum"] == s).sum() == sizes[s]

    def test_sample_weight_assigned_and_positive(self):
        df = _synthetic_candidate_pool(n=400, seed=7)
        sizes = {"A": 5, "B": 5, "C": 5, "D": 5, "E": 5}
        sample = stratified_sample(df, stratum_sizes=sizes, seed=42)
        assert (sample["sample_weight"] > 0).all()

    def test_raises_clearly_when_pool_too_small(self):
        df = _synthetic_candidate_pool(n=20, seed=3)
        with pytest.raises(ValueError, match="only"):
            stratified_sample(df, stratum_sizes=DEFAULT_STRATUM_SIZES, seed=1)


class TestReliabilityDuplicates:
    def test_plants_expected_fraction_with_new_pair_ids(self):
        df = _synthetic_candidate_pool(n=400, seed=7)
        sample = stratified_sample(
            df, stratum_sizes={"A": 5, "B": 5, "C": 5, "D": 5, "E": 5}, seed=42
        )
        out = add_reliability_duplicates(sample, frac=0.10, seed=1)
        n_dupes = out["reliability_duplicate_of"].notna().sum()
        assert n_dupes == max(1, round(len(sample) * 0.10))
        assert len(out) == len(sample) + n_dupes
        dup_rows = out[out["reliability_duplicate_of"].notna()]
        # Duplicate ids must NOT be recognisable by the labeller -- no "-dup"
        # suffix or other visible marker; they live in the same pair_NNNN
        # namespace as ordinary pairs and don't collide with an existing id.
        assert not dup_rows["pair_id"].str.endswith("-dup").any()
        assert dup_rows["pair_id"].str.match(r"^pair_\d{4}$").all()
        assert not (set(dup_rows["pair_id"]) & set(sample["pair_id"]))

    def test_original_pair_ids_still_resolvable(self):
        df = _synthetic_candidate_pool(n=400, seed=7)
        sample = stratified_sample(
            df, stratum_sizes={"A": 5, "B": 5, "C": 5, "D": 5, "E": 5}, seed=42
        )
        out = add_reliability_duplicates(sample, frac=0.10, seed=1)
        dup_rows = out[out["reliability_duplicate_of"].notna()]
        original_ids = set(sample["pair_id"])
        assert set(dup_rows["reliability_duplicate_of"]).issubset(original_ids)

    def test_duplicate_pair_ids_indistinguishable_from_ordinary_ones(self):
        # The whole point: a labeller looking at the queue must not be able
        # to tell a reliability re-ask apart from an ordinary pair by its id
        # alone (format must match, no marker column value leaking through).
        df = _synthetic_candidate_pool(n=400, seed=7)
        sample = stratified_sample(
            df, stratum_sizes={"A": 5, "B": 5, "C": 5, "D": 5, "E": 5}, seed=42
        )
        out = add_reliability_duplicates(sample, frac=0.10, seed=1)
        ordinary_format = sample["pair_id"].str.match(r"^pair_\d{4}$")
        assert ordinary_format.all()
        assert out["pair_id"].str.match(r"^pair_\d{4}$").all()

    def test_reliability_duplicate_of_persisted_in_scores_view(self):
        # The back-pointer must survive into the scores file so the kappa
        # computation can map a duplicate's pair_id back to its original --
        # it must never appear in the labeller-facing view.
        df = _synthetic_candidate_pool(n=400, seed=7)
        sample = stratified_sample(
            df, stratum_sizes={"A": 5, "B": 5, "C": 5, "D": 5, "E": 5}, seed=42
        )
        out = add_reliability_duplicates(sample, frac=0.10, seed=1)
        scores = build_scores_view(out)
        labeller = build_labeller_facing_view(out)
        assert "reliability_duplicate_of" in scores.columns
        assert "reliability_duplicate_of" not in labeller.columns
        dup_rows = out[out["reliability_duplicate_of"].notna()]
        scores_dup_rows = scores[scores["pair_id"].isin(dup_rows["pair_id"])]
        assert scores_dup_rows["reliability_duplicate_of"].notna().all()


class TestBlindSplit:
    def test_labeller_view_excludes_score_columns(self):
        df = _synthetic_candidate_pool(n=50)
        view = build_labeller_facing_view(df)
        assert "match_probability" not in view.columns
        assert "match_weight" not in view.columns
        assert "pair_id" in view.columns

    def test_labeller_view_excludes_score_derived_deny_list(self):
        # stratum and sample_weight are direct proxies for the model's
        # match-probability band (e.g. stratum A = top decile of match
        # weight) -- they must never reach the labeller, same as the raw
        # score columns themselves.
        SCORE_DERIVED_DENY_LIST = {
            "match_probability",
            "match_weight",
            "stratum",
            "sample_weight",
        }
        df = _synthetic_candidate_pool(n=400, seed=7)
        sample = stratified_sample(
            df, stratum_sizes={"A": 5, "B": 5, "C": 5, "D": 5, "E": 5}, seed=42
        )
        view = build_labeller_facing_view(sample)
        assert not (SCORE_DERIVED_DENY_LIST & set(view.columns))

    def test_scores_view_has_score_and_pair_id_only(self):
        df = _synthetic_candidate_pool(n=400, seed=7)
        sample = stratified_sample(
            df, stratum_sizes={"A": 5, "B": 5, "C": 5, "D": 5, "E": 5}, seed=42
        )
        view = build_scores_view(sample)
        assert "match_probability" in view.columns
        assert "left_name_raw" not in view.columns
        assert "pair_id" in view.columns

    def test_labeller_and_scores_views_joinable_on_pair_id(self):
        df = _synthetic_candidate_pool(n=400, seed=7)
        sample = stratified_sample(
            df, stratum_sizes={"A": 5, "B": 5, "C": 5, "D": 5, "E": 5}, seed=42
        )
        labeller = build_labeller_facing_view(sample)
        scores = build_scores_view(sample)
        rejoined = labeller.merge(scores, on="pair_id", how="inner")
        assert len(rejoined) == len(sample)


class TestWriteLabelArtifacts:
    def test_writes_all_three_files_with_consistent_row_counts(self, tmp_path):
        df = _synthetic_candidate_pool(n=400, seed=7)
        sample = stratified_sample(
            df, stratum_sizes={"A": 5, "B": 5, "C": 5, "D": 5, "E": 5}, seed=42
        )
        paths = write_label_artifacts(sample, tmp_path)

        candidates = pd.read_parquet(paths["candidates_parquet"])
        scores = pd.read_parquet(paths["scores_parquet"])
        template = pd.read_csv(paths["labels_template_csv"])

        assert len(candidates) == len(sample)
        assert len(scores) == len(sample)
        assert len(template) == len(sample)
        assert "match_probability" not in candidates.columns
        assert (template["label"].fillna("") == "").all()
