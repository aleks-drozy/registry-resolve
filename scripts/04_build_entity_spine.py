#!/usr/bin/env python
"""Build the final cross-register entity spine from the FROZEN Splink
predictions already on disk. Does NOT re-run Splink (see
link/spine.py's module docstring for why re-running would silently
orphan gold_standard/candidate_scores.parquet and every threshold
conclusion drawn from it -- Splink's train_and_predict uses random
u-sampling + EM, so a re-run produces different probabilities).

Prerequisite: scripts/02_normalise_and_link.py has already been run
(data/interim/*_normalised.parquet and data/out/{tier0,tier1,
candidate_pairs}_*.parquet all exist) AND gold_standard/labels.csv has
real reconciled labels (the threshold below is chosen from that real
evaluation, not guessed).

    python scripts/04_build_entity_spine.py [--review-band]

Outputs:
  data/out/entity_spine.parquet          -- one row per source record
  data/out/entity_spine_summary.csv      -- counts by register x link_method
  data/out/entity_spine_mega_entities.csv -- entities at/above 10 members, for review
  data/out/splink_review_band.parquet    -- (only with --review-band) best
    matches scoring 0.90 <= p < 0.95: candidates, NOT asserted links
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from registry_resolve.link.cluster import cluster_size_distribution, flag_mega_clusters
from registry_resolve.link.spine import build_entity_spine, select_best_match_per_record, spine_summary

DATA_INTERIM = Path("data/interim")
DATA_OUT = Path("data/out")

# Chosen from the real gold-standard evaluation (gold/evaluate.py against
# gold_standard/labels.csv, 330 real reconciled labels, kappa=1.000): at
# 0.95, precision 0.884 (Wilson CI 0.523-0.949) / recall 0.542; at 0.90,
# precision 0.695 / recall 0.577. The 0.05 threshold drop buys ~3.5pp
# recall for ~19pp precision -- for a spine whose claim is "this supplier
# of public money IS this registered company", a wrong assertion is worse
# than a miss. See METHODS.md section 8 for the full argument.
THRESHOLD = 0.95
REVIEW_BAND_LOWER = 0.90


def _verify_procurement_unique_id_integrity(candidate_pairs_path: Path, suppliers_df: pd.DataFrame) -> None:
    """Guard against link/spine.py's documented coupling #2: Model 2's
    unique_id_l is a positional row index into procurement_for_link
    (script 02, line ~285), not a persisted id column. If suppliers_df's
    row order ever changes, this join silently resolves to the WRONG
    supplier. Verify on a real sample before trusting it, every run.
    """
    df = pd.read_parquet(candidate_pairs_path, columns=["unique_id_l", "name_norm_l"]).drop_duplicates("unique_id_l")
    n = min(2000, len(df))
    sample = df.sample(n=n, random_state=20260730) if n else df

    positional_name_norm = suppliers_df.reset_index(drop=True)["name_norm"]
    mismatches = 0
    for _, row in sample.iterrows():
        pos = int(row["unique_id_l"])
        if pos < 0 or pos >= len(positional_name_norm):
            mismatches += 1
            continue
        expected = positional_name_norm.iloc[pos]
        actual = row["name_norm_l"]
        both_null = pd.isna(expected) and pd.isna(actual)
        if not both_null and expected != actual:
            mismatches += 1
    if mismatches:
        raise RuntimeError(
            f"Procurement unique_id integrity check FAILED: {mismatches}/{n} sampled rows' "
            "positional name_norm did not match the prediction file's name_norm_l. "
            "procurement_suppliers_normalised.parquet's row order no longer matches what "
            "Model 2 was trained/predicted against -- do NOT build the spine from this data; "
            "re-derive unique_id or re-run script 02."
        )
    print(f"[integrity] procurement unique_id check: {n}/{n} sampled rows verified OK")


def _verify_matched_ids_exist_in_cro(best_df: pd.DataFrame, cro_ids: set[str], label: str) -> None:
    accepted = best_df.loc[~best_df["is_tie"], "best_right_id"].dropna().astype(str)
    missing = set(accepted) - cro_ids
    if missing:
        raise RuntimeError(
            f"{label}: {len(missing)} accepted best_right_id value(s) do not exist in "
            f"cro_companies_normalised.parquet's company_num -- e.g. {sorted(missing)[:5]}. "
            "Refusing to build a spine with dangling company_num references."
        )
    print(f"[integrity] {label}: all {len(accepted)} accepted matches resolve to a real CRO company_num")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--review-band", action="store_true",
        help=f"Also write data/out/splink_review_band.parquet for {REVIEW_BAND_LOWER} <= p < {THRESHOLD} candidates.",
    )
    args = parser.parse_args(argv)

    required = [
        DATA_INTERIM / "cro_companies_normalised.parquet",
        DATA_INTERIM / "charities_register_normalised.parquet",
        DATA_INTERIM / "procurement_suppliers_normalised.parquet",
        DATA_OUT / "tier0_matches.parquet",
        DATA_OUT / "tier1_matches.parquet",
        DATA_OUT / "candidate_pairs_cro_charities.parquet",
        DATA_OUT / "candidate_pairs_procurement.parquet",
    ]
    for p in required:
        if not p.exists():
            print(f"Missing {p} -- run scripts/02_normalise_and_link.py first.")
            return 1

    cro_df = pd.read_parquet(
        DATA_INTERIM / "cro_companies_normalised.parquet",
        columns=["company_num", "name_raw", "name_norm", "legal_form", "county"],
    )
    charities_df = pd.read_parquet(
        DATA_INTERIM / "charities_register_normalised.parquet",
        columns=[
            "Registered Charity Number", "name_raw", "name_norm", "legal_form",
            "county", "cro_number_norm",
        ],
    )
    suppliers_df = pd.read_parquet(
        DATA_INTERIM / "procurement_suppliers_normalised.parquet",
        columns=["name_raw", "name_norm", "legal_form"],
    )
    tier0_df = pd.read_parquet(
        DATA_OUT / "tier0_matches.parquet", columns=["Registered Charity Number", "company_num"]
    )
    tier1_df = pd.read_parquet(
        DATA_OUT / "tier1_matches.parquet", columns=["Registered Charity Number", "company_num"]
    )

    print(f"[load] cro={len(cro_df)}, charities={len(charities_df)}, suppliers={len(suppliers_df)}")
    print(f"[load] tier0={len(tier0_df)}, tier1={len(tier1_df)}")

    proc_candidates_path = DATA_OUT / "candidate_pairs_procurement.parquet"
    cro_charities_candidates_path = DATA_OUT / "candidate_pairs_cro_charities.parquet"

    _verify_procurement_unique_id_integrity(proc_candidates_path, suppliers_df)

    cro_ids = set(cro_df["company_num"].astype(str))

    preds1 = pd.read_parquet(
        cro_charities_candidates_path, columns=["unique_id_l", "unique_id_r", "match_probability"]
    )
    preds2 = pd.read_parquet(
        proc_candidates_path, columns=["unique_id_l", "unique_id_r", "match_probability"]
    )
    print(f"[load] scored candidate pairs: cro_charities={len(preds1)}, procurement={len(preds2)}")

    splink1_best = select_best_match_per_record(preds1, threshold=THRESHOLD)
    splink2_best = select_best_match_per_record(preds2, threshold=THRESHOLD)
    print(
        f"[splink] best-match-per-record at threshold={THRESHOLD}: "
        f"charities={len(splink1_best)} (ties={int(splink1_best['is_tie'].sum())}), "
        f"procurement={len(splink2_best)} (ties={int(splink2_best['is_tie'].sum())})"
    )

    _verify_matched_ids_exist_in_cro(splink1_best, cro_ids, "Model 1 (charities)")
    _verify_matched_ids_exist_in_cro(splink2_best, cro_ids, "Model 2 (procurement)")

    spine = build_entity_spine(
        cro_df=cro_df,
        charities_df=charities_df,
        suppliers_df=suppliers_df,
        tier0_df=tier0_df,
        tier1_matched_df=tier1_df,
        splink1_best=splink1_best,
        splink2_best=splink2_best,
        threshold=THRESHOLD,
        spine_built_at=pd.Timestamp.utcnow().isoformat(),
    )
    spine.to_parquet(DATA_OUT / "entity_spine.parquet", index=False)
    print(f"[spine] {len(spine)} rows written to data/out/entity_spine.parquet")

    summary = spine_summary(spine)
    summary.to_csv(DATA_OUT / "entity_spine_summary.csv", index=False)
    print("[spine] summary by source_register x link_method:")
    print(summary.to_string(index=False))

    size_dist = cluster_size_distribution(spine, cluster_id_col="entity_id")
    mega = flag_mega_clusters(spine, cluster_id_col="entity_id", size_threshold=10)
    mega.to_csv(DATA_OUT / "entity_spine_mega_entities.csv", index=False)
    print(f"[spine] entity-size distribution (top 10 rows):\n{size_dist.head(10).to_string(index=False)}")
    print(f"[spine] {len(mega)} mega-entities (>=10 members) written to entity_spine_mega_entities.csv")

    if args.review_band:
        splink1_090 = select_best_match_per_record(preds1, threshold=REVIEW_BAND_LOWER)
        splink2_090 = select_best_match_per_record(preds2, threshold=REVIEW_BAND_LOWER)

        def _review_rows(best_090: pd.DataFrame, source_register: str) -> pd.DataFrame:
            band = best_090[
                (~best_090["is_tie"])
                & (best_090["best_probability"] >= REVIEW_BAND_LOWER)
                & (best_090["best_probability"] < THRESHOLD)
            ].copy()
            band["source_register"] = source_register
            return band

        review = pd.concat(
            [_review_rows(splink1_090, "charities"), _review_rows(splink2_090, "procurement")],
            ignore_index=True,
        )
        review.to_parquet(DATA_OUT / "splink_review_band.parquet", index=False)
        print(
            f"[review-band] {len(review)} candidate (not asserted) matches in "
            f"[{REVIEW_BAND_LOWER}, {THRESHOLD}) written to splink_review_band.parquet"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
