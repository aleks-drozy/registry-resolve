"""Name normalisation shared across CRO, Charities, and Procurement.

Built once, used everywhere — this is where most of the real engineering in
Slice 1 lives (per the project plan). Pipeline:

  name_raw --repair_mojibake--> --fold_diacritics--> name_ascii
  name_ascii --basic_clean--> name_norm
  name_norm --extract_legal_form--> (name_core, legal_form)

Legal form is split into its own comparison feature rather than deleted,
because "LTD" vs "CLG" vs "DAC" is exactly the kind of difference that
should make two otherwise-identical names NOT match.
"""

from __future__ import annotations

import re
import unicodedata

# --- mojibake repair -------------------------------------------------------

# Common cp1252-bytes-decoded-as-utf-8 (or vice versa) mis-decodes seen in
# Irish open data exports. This is a defensive net for data that has already
# been mis-decoded upstream of us — the ingest modules should always read
# with the correct encoding in the first place (see ingest/charities.py,
# ingest/procurement.py), so in the normal path this function is a no-op.
_MOJIBAKE_MAP = {
    "�": "",  # unicode replacement character -> drop
    "Ã©": "é",
    "Ã¡": "á",
    "Ã­": "í",
    "Ã³": "ó",
    "Ãº": "ú",
    "â€™": "'",
    "â€œ": '"',
    "â€\x9d": '"',
    "â€“": "-",
}


def repair_mojibake(text: str) -> str:
    if text is None:
        return text
    out = text
    for bad, good in _MOJIBAKE_MAP.items():
        out = out.replace(bad, good)
    return out


def fold_diacritics(text: str) -> str:
    """NFKD-decompose and strip combining marks: 'Cáirdeas' -> 'Cairdeas'."""
    if text is None:
        return text
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


_PUNCT_RE = re.compile(r"[^A-Z0-9 ]")
_WS_RE = re.compile(r"\s+")


def basic_clean(text: str) -> str:
    """Upper-case, strip punctuation (keep alphanumerics + space), collapse whitespace."""
    if text is None:
        return ""
    upper = text.upper()
    no_punct = _PUNCT_RE.sub(" ", upper)
    collapsed = _WS_RE.sub(" ", no_punct).strip()
    return collapsed


# --- legal form extraction --------------------------------------------------

# Ordered: longer/more specific phrases first so they win over short ones
# (e.g. "COMPANY LIMITED BY GUARANTEE" must match before bare "LIMITED").
LEGAL_FORM_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bCUIDEACHTA FAOI THEORAINN RATHAIOCHTA\b"), "CLG"),
    (re.compile(r"\bCOMPANY LIMITED BY GUARANTEE\b"), "CLG"),
    (re.compile(r"\bCLG\b"), "CLG"),
    (re.compile(r"\bDESIGNATED ACTIVITY COMPANY\b"), "DAC"),
    (re.compile(r"\bDAC\b"), "DAC"),
    (re.compile(r"\bPUBLIC LIMITED COMPANY\b"), "PLC"),
    (re.compile(r"\bPLC\b"), "PLC"),
    (re.compile(r"\bUNLIMITED COMPANY\b"), "UC"),
    (re.compile(r"\bUC\b"), "UC"),
    (re.compile(r"\bINVESTMENT COMPANY WITH VARIABLE CAPITAL\b"), "ICAV"),
    (re.compile(r"\bICAV\b"), "ICAV"),
    (re.compile(r"\bCO OPERATIVE SOCIETY\b"), "COOP"),
    (re.compile(r"\bCO OP\b"), "COOP"),
    (re.compile(r"\bTEORANTA\b"), "TEO"),
    (re.compile(r"\bTEO\b"), "TEO"),
    (re.compile(r"\bLIMITED\b"), "LTD"),
    (re.compile(r"\bLTD\b"), "LTD"),
]


def extract_legal_form(name_norm: str) -> tuple[str, str]:
    """Split a cleaned (basic_clean'd) name into (name_core, legal_form_code).

    legal_form_code is "" if no known legal form suffix/token is found.
    Only the first matching pattern (by priority order above) is removed;
    a name should carry one legal form, not several.
    """
    if not name_norm:
        return "", ""
    for pattern, code in LEGAL_FORM_PATTERNS:
        if pattern.search(name_norm):
            core = pattern.sub(" ", name_norm)
            core = _WS_RE.sub(" ", core).strip()
            return core, code
    return name_norm, ""


# --- trading-as splitting ----------------------------------------------------

_TRADING_AS_RE = re.compile(r"\btrading as\b|\bt/a\b", re.IGNORECASE)


def split_trading_as(name_raw: str) -> tuple[str, str | None]:
    """Split "X trading as Y" / "X t/a Y" into (legal_name_variant, trading_name_variant).

    trading_name_variant is None when there is no "trading as"/"t/a" marker.
    """
    if not name_raw:
        return name_raw, None
    match = _TRADING_AS_RE.search(name_raw)
    if not match:
        return name_raw.strip(), None
    legal = name_raw[: match.start()].strip()
    trading = name_raw[match.end() :].strip()
    return legal, (trading or None)


# --- full feature build -------------------------------------------------------


def build_name_features(name_raw: str) -> dict:
    """Build the full set of name comparison features from a raw name string."""
    repaired = repair_mojibake(name_raw) if name_raw else ""
    ascii_form = fold_diacritics(repaired) if repaired else ""
    norm = basic_clean(ascii_form)
    core, legal_form = extract_legal_form(norm)
    # A handful of real names (verified 2026-07-31: 5 across the CRO and
    # procurement data, e.g. a name that is legally just "LIMITED") reduce to
    # an empty string once the legal-form suffix is stripped. An empty string
    # is not a SQL NULL, so Splink's automatic null-level handling never sees
    # it -- and DuckDB's JACCARD() function errors ("argument too short") the
    # moment it has to compare a zero-length string. Normalise "no real core
    # name left" to an actual None here so it is treated as null everywhere
    # downstream, the same as a genuinely missing name.
    core = core if core else None
    return {
        "name_raw": name_raw,
        "name_ascii": ascii_form,
        "name_norm": norm,
        "name_core": core,
        "legal_form": legal_form,
    }
