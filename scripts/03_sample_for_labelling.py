#!/usr/bin/env python
"""Build the stratified ~300-pair gold-standard sample for human labelling.

Prerequisite: scripts/02_normalise_and_link.py has been run and
data/out/candidate_pairs_*.parquet exist.

    python scripts/03_sample_for_labelling.py

Combines both Splink models' scored candidate pairs into one pool, reshapes
Splink's ``_l``/``_r``-suffixed columns into the left_*/right_* schema
gold/sample.py expects, draws the stratified sample (A/B/C/D/E, ~300 pairs),
plants the 10% reliability duplicates, and writes:

  gold_standard/candidates_to_label.parquet  -- BLIND, no score column
  gold_standard/candidate_scores.parquet     -- pair_id + score, separate file
  gold_standard/labels_template.csv          -- same pairs, empty label column

gold_standard/labels.csv is NEVER touched by this script -- it is written
only by gold/label_app.py (or by hand, offline, from labels_template.csv),
one row per human decision.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from registry_resolve.gold.sample import add_reliability_duplicates, assign_pair_ids, stratified_sample, write_label_artifacts

DATA_OUT = Path("data/out")
GOLD_DIR = Path("gold_standard")


def _reshape_splink_predictions(df: pd.DataFrame, left_source: str, right_source: str) -> pd.DataFrame:
    """Splink's predict() output has *_l / *_r suffixed columns for every
    retained input column (retain_matching_columns=True). Reshape into the
    left_*/right_* schema gold/sample.py's LABELLER_FACING_COLUMNS and
    stratum-D detectors expect.
    """

    def col(base: str, side: str) -> pd.Series:
        candidate = f"{base}_{side}"
        if candidate in df.columns:
            return df[candidate]
        return pd.Series([None] * len(df))

    out = pd.DataFrame(
        {
            "left_source": left_source,
            "left_id": col("unique_id", "l"),
            "left_name_raw": col("company_name", "l").combine_first(
                col("Registered Charity Name", "l")
            ).combine_first(col("legal_name_variant", "l")),
            "left_name_norm": col("name_norm", "l"),
            "left_name_core": col("name_core", "l"),
            "left_legal_form": col("legal_form", "l"),
            "left_address": col("address_combined", "l").combine_first(col("Primary Address", "l")),
            "left_county": col("county", "l"),
            "right_source": right_source,
            "right_id": col("unique_id", "r"),
            "right_name_raw": col("company_name", "r"),
            "right_name_norm": col("name_norm", "r"),
            "right_name_core": col("name_core", "r"),
            "right_legal_form": col("legal_form", "r"),
            "right_address": col("address_combined", "r"),
            "right_county": col("county", "r"),
            "match_probability": df["match_probability"],
            "match_weight": df["match_weight"],
            "award_date": col("award_date", "l"),
            "company_reg_date": col("company_reg_date", "r"),
            "comp_dissolved_date": col("comp_dissolved_date", "r"),
            "left_trading_name_variant": col("trading_name_variant", "l"),
            "right_trading_name_variant": col("trading_name_variant", "r"),
        }
    )
    return out


def main() -> int:
    cro_charities_path = DATA_OUT / "candidate_pairs_cro_charities.parquet"
    procurement_path = DATA_OUT / "candidate_pairs_procurement.parquet"
    for p in (cro_charities_path, procurement_path):
        if not p.exists():
            print(f"Missing {p} -- run scripts/02_normalise_and_link.py first.")
            return 1

    model1 = _reshape_splink_predictions(
        pd.read_parquet(cro_charities_path), "charities", "cro"
    )
    model2 = _reshape_splink_predictions(
        pd.read_parquet(procurement_path), "procurement", "cro_spine"
    )
    pool = pd.concat([model1, model2], ignore_index=True)
    pool = assign_pair_ids(pool)

    print(f"[sample] candidate pool: {len(pool)} pairs across both models")

    sample = stratified_sample(pool, seed=20260730)
    sample = add_reliability_duplicates(sample, frac=0.10, seed=20260730)
    print(f"[sample] drew {len(sample)} pairs (including reliability duplicates)")

    paths = write_label_artifacts(sample, GOLD_DIR)
    for name, path in paths.items():
        print(f"[sample] wrote {name}: {path}")

    print(
        "\nNext step: label them. Run "
        "`streamlit run src/registry_resolve/gold/label_app.py`, or fill in "
        "gold_standard/labels_template.csv by hand and save your completed "
        "rows into gold_standard/labels.csv (append-only, same columns)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
