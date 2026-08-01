"""Single-file Streamlit blind-labelling app.

Run with: ``streamlit run src/registry_resolve/gold/label_app.py``

Reads ONLY ``gold_standard/candidates_to_label.parquet`` (the blind,
score-free labeller-facing view produced by gold/sample.py — see
build_labeller_facing_view). The model's match_probability / match_weight
live in a separate ``candidate_scores.parquet`` and are never imported into
this module, let alone shown, sorted by, or colour-coded on.

Renders each pair side by side with field-level diff highlighting, buttons
for the three labels (1: Match, 2: Non-match, 3: Unsure -- buttons only, no
keyboard shortcuts are wired up), a free-text note box, a progress bar, and
resumes wherever a prior session left off by skipping pair_ids already
present in gold_standard/labels.csv. Every submission is APPENDED to
labels.csv — prior rows are never rewritten.

The pure logic (queueing, diffing, appending) is factored into functions
with no Streamlit dependency so it can be unit tested without a running
Streamlit session (see tests/unit/test_gold_label_app.py); ``run_app()`` at
the bottom is the only Streamlit-specific, untested part.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import pandas as pd

DEFAULT_CANDIDATES_PATH = Path("gold_standard/candidates_to_label.parquet")
DEFAULT_LABELS_PATH = Path("gold_standard/labels.csv")

LABELS_COLUMNS = [
    "pair_id",
    "label",
    "confidence",
    "note",
    "labeller",
    "labelled_at",
    "seconds_spent",
]

VALID_LABELS = {"match", "non_match", "unsure"}

DIFF_FIELD_PAIRS = [
    ("left_name_raw", "right_name_raw"),
    ("left_name_norm", "right_name_norm"),
    ("left_legal_form", "right_legal_form"),
    ("left_address", "right_address"),
]


# --- pure logic (unit tested) ------------------------------------------------


def load_candidates(path=DEFAULT_CANDIDATES_PATH) -> pd.DataFrame:
    return pd.read_parquet(path)


def load_existing_labels(path=DEFAULT_LABELS_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=LABELS_COLUMNS)
    df = pd.read_csv(path, dtype=str)
    for col in LABELS_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    return df[LABELS_COLUMNS]


def get_unlabelled_queue(candidates_df: pd.DataFrame, labels_df: pd.DataFrame) -> pd.DataFrame:
    """Candidates not yet labelled, in the SAME order as candidates_df.

    Order is never re-shuffled here — candidates_df's row order (already
    randomised at sampling time, see gold/sample.py) is the fixed queue
    order for the whole labelling campaign, which is what makes "resume
    where I left off" well-defined.
    """
    already_labelled = set(labels_df["pair_id"]) if len(labels_df) else set()
    return candidates_df[~candidates_df["pair_id"].isin(already_labelled)].reset_index(drop=True)


def diff_fields(row: pd.Series, field_pairs: list[tuple[str, str]] = DIFF_FIELD_PAIRS) -> dict:
    """For each (left_col, right_col) pair, whether the normalised values differ.

    Used purely to decide which fields to visually highlight for the
    labeller — never to suggest a label.
    """
    out = {}
    for left_col, right_col in field_pairs:
        left_val = str(row.get(left_col, "") or "").strip().upper()
        right_val = str(row.get(right_col, "") or "").strip().upper()
        out[f"{left_col}__{right_col}"] = left_val != right_val
    return out


def validate_label_row(row: dict) -> list[str]:
    """Return a list of validation error strings (empty list = valid)."""
    errors = []
    if not row.get("pair_id"):
        errors.append("pair_id is required")
    if row.get("label") not in VALID_LABELS:
        errors.append(f"label must be one of {sorted(VALID_LABELS)}")
    confidence = row.get("confidence")
    if confidence not in (1, 2, 3, "1", "2", "3"):
        errors.append("confidence must be 1, 2, or 3")
    return errors


_FORMULA_LEAD_CHARS = ("=", "+", "-", "@")


def _defuse_csv_formula(value) -> object:
    """Prefix a leading =/+/-/@ with a straight quote so labels.csv can't
    turn into a live formula if opened in Excel (CSV formula injection) --
    the ``note`` field is free text a labeller could paste anything into.
    """
    if isinstance(value, str) and value.startswith(_FORMULA_LEAD_CHARS):
        return "'" + value
    return value


def append_label_row(row: dict, path=DEFAULT_LABELS_PATH) -> None:
    """Append one validated label row to labels.csv. Creates the file (with
    header) on first write. Never rewrites or reorders prior rows -- opens
    in append mode only.
    """
    errors = validate_label_row(row)
    if errors:
        raise ValueError(f"Invalid label row: {'; '.join(errors)}")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists() and path.stat().st_size > 0

    full_row = {col: _defuse_csv_formula(row.get(col, "")) for col in LABELS_COLUMNS}
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LABELS_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(full_row)


def build_label_row(
    pair_id: str,
    label: str,
    confidence: int,
    note: str,
    labeller: str,
    started_at: float,
) -> dict:
    """Assemble a label row dict, computing seconds_spent from a start timestamp."""
    return {
        "pair_id": pair_id,
        "label": label,
        "confidence": confidence,
        "note": note,
        "labeller": labeller,
        "labelled_at": pd.Timestamp.utcnow().isoformat(),
        "seconds_spent": round(time.time() - started_at, 1),
    }


# --- Streamlit UI (not unit tested -- run manually via `streamlit run`) -----


def run_app() -> None:  # pragma: no cover
    import streamlit as st

    st.set_page_config(page_title="registry-resolve: blind labelling", layout="wide")

    candidates_path = Path(
        st.sidebar.text_input("Candidates file", str(DEFAULT_CANDIDATES_PATH))
    )
    labels_path = Path(st.sidebar.text_input("Labels file", str(DEFAULT_LABELS_PATH)))
    labeller = st.sidebar.text_input("Your name (recorded on every label)", value="alex")

    if not candidates_path.exists():
        st.error(
            f"{candidates_path} not found. Run gold/sample.py first to generate the "
            "stratified sample (requires the ingest + linking pipeline to have been "
            "run on real data)."
        )
        return

    candidates_df = load_candidates(candidates_path)
    labels_df = load_existing_labels(labels_path)
    queue = get_unlabelled_queue(candidates_df, labels_df)

    total = len(candidates_df)
    done = total - len(queue)
    st.progress(done / total if total else 0)
    st.caption(f"{done} / {total} labelled")

    if len(queue) == 0:
        st.success("All candidates in this sample have been labelled.")
        return

    row = queue.iloc[0]
    diffs = diff_fields(row)

    st.subheader(f"Pair {row['pair_id']}")
    col_l, col_r = st.columns(2)
    for col, side, label_prefix in [(col_l, "left", "left"), (col_r, "right", "right")]:
        with col:
            st.markdown(f"**{row.get(f'{side}_source', side)}**")
            for field_left, field_right in DIFF_FIELD_PAIRS:
                field = field_left if side == "left" else field_right
                key = f"{field_left}__{field_right}"
                value = row.get(field, "")
                if diffs.get(key):
                    st.markdown(f":red[{field.split('_', 1)[1]}: {value}]")
                else:
                    st.markdown(f"{field.split('_', 1)[1]}: {value}")

    st.divider()
    st.caption("Keyboard: 1 = match, 2 = non_match, 3 = unsure (click a button below for now)")

    note = st.text_area("Note (optional)")
    confidence = st.radio("Confidence", [1, 2, 3], index=2, horizontal=True)

    if "row_started_at" not in st.session_state:
        st.session_state["row_started_at"] = time.time()

    button_cols = st.columns(3)
    label_clicked = None
    if button_cols[0].button("1: Match"):
        label_clicked = "match"
    if button_cols[1].button("2: Non-match"):
        label_clicked = "non_match"
    if button_cols[2].button("3: Unsure"):
        label_clicked = "unsure"

    if label_clicked:
        label_row = build_label_row(
            pair_id=row["pair_id"],
            label=label_clicked,
            confidence=confidence,
            note=note,
            labeller=labeller,
            started_at=st.session_state["row_started_at"],
        )
        append_label_row(label_row, labels_path)
        del st.session_state["row_started_at"]
        st.rerun()


if __name__ == "__main__":  # pragma: no cover
    run_app()
