"""Clustering of scored pairwise predictions into entities.

Written but only meant to be *run* at a provisional threshold before real
labels exist — the real threshold is chosen later from the labelled
evaluation (gold/evaluate.py), never hardcoded here. Cluster-size
distribution is always logged alongside any clustering run so
transitive-closure "mega-clusters" (a known Splink failure mode: A-B and
B-C both score above threshold but A and C are unrelated, and clustering
merges all three) get flagged rather than silently accepted.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def cluster_at_threshold(
    linker: Any,
    predictions: Any,
    threshold_match_probability: float,
) -> Any:
    """Wrap linker.clustering.cluster_pairwise_predictions_at_threshold.

    Returns a Splink SplinkDataFrame of clusters (call ``.as_pandas_dataframe()``
    on the result to materialise it).
    """
    return linker.clustering.cluster_pairwise_predictions_at_threshold(
        predictions, threshold_match_probability=threshold_match_probability
    )


def cluster_size_distribution(clusters_df: pd.DataFrame, cluster_id_col: str = "cluster_id") -> pd.DataFrame:
    """Distribution of cluster sizes, largest first.

    A long tail dominated by size-1 clusters with a handful of very large
    clusters is the signature of the mega-cluster failure mode the plan
    asks to watch for.
    """
    sizes = clusters_df.groupby(cluster_id_col).size().rename("cluster_size")
    dist = sizes.value_counts().rename("num_clusters").sort_index(ascending=False)
    out = dist.reset_index().rename(columns={"index": "cluster_size"})
    out = out.sort_values("cluster_size", ascending=False).reset_index(drop=True)
    return out


def flag_mega_clusters(
    clusters_df: pd.DataFrame, cluster_id_col: str = "cluster_id", size_threshold: int = 10
) -> pd.DataFrame:
    """Return clusters at/above ``size_threshold`` members for manual review.

    A reasonable default (10) is provided but this is a diagnostic knob, not
    a claim about what "too big" means for this specific population —
    that judgement belongs in METHODS.md once real data has been run
    through this.
    """
    sizes = clusters_df.groupby(cluster_id_col).size().rename("cluster_size")
    big = sizes[sizes >= size_threshold]
    return big.reset_index().sort_values("cluster_size", ascending=False).reset_index(drop=True)
