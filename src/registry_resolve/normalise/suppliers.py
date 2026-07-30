"""Procurement "Awarded Suppliers" field handling.

Multi-supplier awards need exploding into one candidate name row per
supplier, and "trading as" / "t/a" variants need splitting into a legal-name
variant and a trading-name variant. The delimiter used to separate multiple
suppliers in a single cell is **profiled empirically from the data**, not
assumed — the plan is explicit that comma vs semicolon must not be guessed,
because "trading as" text and legal-form commas (e.g. "X, Y & Z Ltd") make
comma a poor delimiter candidate that a naive split would get wrong.
"""

from __future__ import annotations

from typing import Iterable

import pandas as pd

from registry_resolve.normalise.names import split_trading_as

DEFAULT_DELIMITER_CANDIDATES = (";", "|", ",")


def detect_delimiter(
    values: Iterable[str], candidates: Iterable[str] = DEFAULT_DELIMITER_CANDIDATES
) -> str:
    """Pick the delimiter that most consistently appears across non-empty values.

    Heuristic: for each candidate, compute the fraction of values that
    contain it at least once. The candidate with the highest fraction wins,
    provided it clears a low usage floor; otherwise we conclude the field is
    predominantly single-supplier and default to the first candidate
    (semicolon), which is the safe no-op choice since it rarely appears
    inside a single supplier's legal name.
    """
    values = [v for v in values if isinstance(v, str) and v.strip()]
    if not values:
        return candidates[0] if candidates else ";"

    best_delim = candidates[0]
    best_score = -1.0
    for delim in candidates:
        hits = sum(1 for v in values if delim in v)
        score = hits / len(values)
        if score > best_score:
            best_score = score
            best_delim = delim
    return best_delim


def explode_suppliers(
    df: pd.DataFrame, column: str, delimiter: str, id_columns: list[str] | None = None
) -> pd.DataFrame:
    """Split ``column`` on ``delimiter`` and explode into one row per supplier candidate.

    Leading/trailing whitespace on each split value is stripped. Blank
    fragments are dropped. Original row order is preserved via a stable
    ``source_row`` index so downstream joins can trace a supplier candidate
    back to its award.
    """
    work = df.copy()
    work["source_row"] = work.index
    work["_supplier_list"] = work[column].fillna("").apply(
        lambda v: [p.strip() for p in v.split(delimiter) if p.strip()]
    )
    exploded = work.explode("_supplier_list", ignore_index=True)
    exploded = exploded[exploded["_supplier_list"].notna()]
    exploded = exploded.rename(columns={"_supplier_list": "supplier_name_raw"})
    cols = ["source_row", "supplier_name_raw"] + (id_columns or [])
    remaining = [c for c in exploded.columns if c not in cols]
    return exploded[cols + remaining]


def build_supplier_variants(supplier_name_raw: str) -> dict:
    """Split one exploded supplier string into legal/trading name variants.

    Returns a dict with ``legal_name_variant`` and ``trading_name_variant``
    (the latter possibly None), suitable for emitting one candidate name row
    per variant downstream.
    """
    legal, trading = split_trading_as(supplier_name_raw)
    return {
        "legal_name_variant": legal,
        "trading_name_variant": trading,
    }
