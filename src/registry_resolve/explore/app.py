"""Read-only Streamlit explorer for the built entity spine.

Run with: ``streamlit run src/registry_resolve/explore/app.py``

Every page is READ-ONLY and queries data/out/entity_spine.parquet directly
via DuckDB rather than loading the full ~898k-row spine into pandas per
interaction. There is no trustee data anywhere in the spine to accidentally
surface: ingest/charities.py drops the `Trustees (Start Date)` column at
ingest, before normalisation, before linking (see its GDPR note) -- it
never reaches entity_spine.parquet in the first place.

The "Resolution overview" page deliberately does NOT aggregate
`Sum of Awarded Value (EUR)` -- that column is free text with its own
encoding quirks, and parsing it correctly is unstarted normalisation work
with its own error modes, not something to bolt onto a read-only viewer.

The pure logic (search, entity-card assembly, summary loading) is
factored into functions with no Streamlit dependency, unit tested against
a tiny synthetic parquet fixture (see tests/unit/test_explore_app.py);
``run_app()`` at the bottom is the only Streamlit-specific, untested part
-- same split as gold/label_app.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

# The package isn't installed (no `pip install -e .` in this environment --
# pytest gets `src` on its path via pyproject.toml's `pythonpath` setting,
# but a plain `streamlit run` invocation doesn't). Same fix scripts/02 and
# scripts/04 already use.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import duckdb
import pandas as pd

from registry_resolve.normalise.names import build_name_features

DEFAULT_SPINE_PATH = Path("data/out/entity_spine.parquet")
DEFAULT_SUMMARY_PATH = Path("data/out/entity_spine_summary.csv")
DEFAULT_TIER0_COVERAGE_PATH = Path("data/out/tier0_coverage_report.csv")
DEFAULT_LABELS_PATH = Path("gold_standard/labels.csv")
DEFAULT_SCORES_PATH = Path("gold_standard/candidate_scores.parquet")

SPINE_DISPLAY_COLUMNS = [
    "entity_id", "source_register", "source_record_id", "name_raw",
    "legal_form", "county", "link_method", "matched_company_num",
    "splink_match_probability", "splink_runner_up_probability",
]


# --- pure logic (unit tested) ------------------------------------------------


def normalise_search_query(query: str) -> str | None:
    """Normalise a free-text search box entry the same way the spine's own
    ``name_norm`` was built, so a search for "cairdeas" finds "CAIRDEAS"
    (fada-folded) entities too."""
    if not query or not query.strip():
        return None
    return build_name_features(query)["name_norm"]


def search_entities(spine_path, name_norm_query: str, limit: int = 20) -> pd.DataFrame:
    """Entity-level search: distinct entities with >=1 member whose
    name_norm contains the query, most-linked first. Runs entirely inside
    DuckDB against the parquet file -- never loads the full spine into
    pandas.
    """
    sql = """
        SELECT entity_id, any_value(name_raw) AS sample_name, count(*) AS n_records
        FROM read_parquet(?)
        WHERE name_norm LIKE '%' || ? || '%'
        GROUP BY entity_id
        ORDER BY n_records DESC, sample_name
        LIMIT ?
    """
    return duckdb.execute(sql, [str(spine_path), name_norm_query, limit]).fetchdf()


def load_entity_members(spine_path, entity_id: str) -> pd.DataFrame:
    """All member rows for one entity, cross-register, for the entity card."""
    sql = """
        SELECT * FROM read_parquet(?)
        WHERE entity_id = ?
        ORDER BY source_register, source_record_id
    """
    df = duckdb.execute(sql, [str(spine_path), entity_id]).fetchdf()
    cols = [c for c in SPINE_DISPLAY_COLUMNS if c in df.columns]
    return df[cols]


def load_resolution_summary(summary_path=DEFAULT_SUMMARY_PATH) -> pd.DataFrame:
    return pd.read_csv(summary_path)


def load_tier0_coverage_table(coverage_path=DEFAULT_TIER0_COVERAGE_PATH) -> pd.DataFrame:
    return pd.read_csv(coverage_path)


def entity_size_distribution(spine_path, top_n: int = 15) -> pd.DataFrame:
    """Cluster-size distribution computed inside DuckDB (never a full
    pandas load of the spine) -- same shape as link/cluster.py's
    cluster_size_distribution (cluster_size, num_clusters, largest
    first), without needing the raw spine in memory to get it.
    """
    sql = """
        SELECT cluster_size, count(*) AS num_clusters FROM (
            SELECT entity_id, count(*) AS cluster_size
            FROM read_parquet(?)
            GROUP BY entity_id
        )
        GROUP BY cluster_size
        ORDER BY cluster_size DESC
        LIMIT ?
    """
    return duckdb.execute(sql, [str(spine_path), top_n]).fetchdf()


def match_quality_table(labels_path=DEFAULT_LABELS_PATH, scores_path=DEFAULT_SCORES_PATH) -> pd.DataFrame:
    """Reuses gold/evaluate.py's own PR-curve function -- never
    reimplements precision/recall math in the viewer."""
    from registry_resolve.gold.evaluate import load_labels, pr_curve

    labels_df = load_labels(labels_path)
    if len(labels_df) == 0 or not Path(scores_path).exists():
        return pd.DataFrame()
    scores_df = pd.read_parquet(scores_path)
    return pr_curve(labels_df, scores_df, thresholds=[0.70, 0.80, 0.90, 0.95, 0.98])


def reliability_summary(labels_path=DEFAULT_LABELS_PATH, scores_path=DEFAULT_SCORES_PATH) -> dict:
    """Reuses gold/evaluate.py's own kappa computation and this project's
    own KAPPA_BANDS verdict bar -- never reimplements or re-decides it."""
    from registry_resolve.gold.evaluate import (
        cohens_kappa,
        describe_kappa,
        load_labels,
        reliability_duplicate_pairs,
    )

    labels_df = load_labels(labels_path)
    if len(labels_df) == 0 or not Path(scores_path).exists():
        return {"n_pairs": 0, "po": float("nan"), "pe": float("nan"), "kappa": float("nan"), "verdict": "no labels yet"}
    scores_df = pd.read_parquet(scores_path)
    pairs = reliability_duplicate_pairs(labels_df, scores_df)
    stats = cohens_kappa(pairs)
    stats["verdict"] = describe_kappa(stats["kappa"])
    return stats


# --- Streamlit UI (not unit tested -- run manually via `streamlit run`) -----


def _render_entity_lookup_page(st, spine_path: Path) -> None:  # pragma: no cover
    st.header("Entity lookup")
    query = st.text_input("Search by name (any register)")
    normalised = normalise_search_query(query)
    if not normalised:
        st.caption("Type a name to search across CRO, Charities, and Procurement.")
        return

    results = search_entities(spine_path, normalised)
    if len(results) == 0:
        st.info("No entities found.")
        return

    labels = [f"{row.sample_name} — {row.n_records} record(s)" for row in results.itertuples()]
    choice = st.selectbox("Matches", options=range(len(results)), format_func=lambda i: labels[i])
    entity_id = results.iloc[choice]["entity_id"]

    members = load_entity_members(spine_path, entity_id)
    st.subheader(entity_id)
    st.dataframe(members, use_container_width=True)


def _render_resolution_overview_page(st, spine_path: Path) -> None:  # pragma: no cover
    st.header("Resolution overview")

    st.subheader("Counts by register x link method")
    st.dataframe(load_resolution_summary(), use_container_width=True)

    st.subheader("Tier-0 (CRO Number ID join) coverage by governing form")
    st.caption(
        "Coverage tracks legal form directly -- CLGs join at ~99%, school "
        "boards at <2%, because school boards genuinely aren't companies."
    )
    st.dataframe(load_tier0_coverage_table(), use_container_width=True)

    st.subheader("Entity-size distribution (top 15)")
    st.caption(
        "A handful of very large entities (e.g. a major consultancy winning "
        "hundreds of framework call-offs) is expected, not a bug -- see "
        "METHODS.md section 9 for a spot-check of the largest ones."
    )
    st.dataframe(entity_size_distribution(spine_path), use_container_width=True)


def _render_match_quality_page(st) -> None:  # pragma: no cover
    st.header("Match quality")
    st.caption(
        "Reused directly from gold/evaluate.py -- this page never "
        "recomputes precision/recall/kappa itself."
    )

    rel = reliability_summary()
    if rel["n_pairs"] == 0:
        st.warning("No gold labels found yet.")
        return

    st.metric("Cohen's kappa (self-consistency)", f"{rel['kappa']:.3f}", rel["verdict"])

    curve = match_quality_table()
    st.subheader("Precision / recall by threshold (population-reweighted)")
    st.caption("Wide Wilson CIs at n~300 -- see METHODS.md section 8. Do not round these up.")
    st.dataframe(curve, use_container_width=True)


def run_app() -> None:  # pragma: no cover
    import streamlit as st

    st.set_page_config(page_title="registry-resolve: entity explorer", layout="wide")
    st.sidebar.title("registry-resolve")
    st.sidebar.caption("Read-only. Never surfaces trustee data (dropped at ingest).")

    spine_path = Path(st.sidebar.text_input("Entity spine file", str(DEFAULT_SPINE_PATH)))
    if not spine_path.exists():
        st.error(
            f"{spine_path} not found. Run scripts/04_build_entity_spine.py first "
            "(requires the ingest + linking + labelling pipeline to have been run "
            "on real data)."
        )
        return

    page = st.sidebar.radio("Page", ["Entity lookup", "Resolution overview", "Match quality"])
    if page == "Entity lookup":
        _render_entity_lookup_page(st, spine_path)
    elif page == "Resolution overview":
        _render_resolution_overview_page(st, spine_path)
    else:
        _render_match_quality_page(st)


if __name__ == "__main__":  # pragma: no cover
    run_app()
