"""Address normalisation.

Address comparisons only apply to the CRO<->Charity model (Model 1) —
procurement carries no address at all, so that model must be null-tolerant
by design rather than trying to normalise a column that doesn't exist.

CRO: structured into company_address_1..4 + eircode.
Charities: one free-text "Primary Address" field with county typically at
the end.
"""

from __future__ import annotations

import re

from registry_resolve.normalise.names import basic_clean

IRISH_COUNTIES = [
    "ANTRIM", "ARMAGH", "CARLOW", "CAVAN", "CLARE", "CORK", "DERRY",
    "DONEGAL", "DOWN", "DUBLIN", "FERMANAGH", "GALWAY", "KERRY", "KILDARE",
    "KILKENNY", "LAOIS", "LEITRIM", "LIMERICK", "LONGFORD", "LOUTH", "MAYO",
    "MEATH", "MONAGHAN", "OFFALY", "ROSCOMMON", "SLIGO", "TIPPERARY",
    "TYRONE", "WATERFORD", "WESTMEATH", "WEXFORD", "WICKLOW",
]

# Longest-first so "SOUTH DUBLIN" style variants don't get cut short; and CO.
# prefix is stripped by basic_clean already ("CO." -> "CO" as punctuation).
_COUNTY_RE = re.compile(
    r"\b(?:CO )?(" + "|".join(IRISH_COUNTIES) + r")\b"
)


def normalise_address(text: str) -> str:
    """Upper-case, strip punctuation, collapse whitespace — same recipe as names."""
    return basic_clean(text)


def extract_county(address_text: str) -> str | None:
    """Best-effort extraction of an Irish county from free-text address.

    Charity addresses tend to carry the county at/near the end
    (e.g. "...  Dublin, Co. Dublin"); this searches the whole normalised
    string for the last county mention, which handles that pattern and the
    "Co. X" prefix form.
    """
    if not address_text:
        return None
    norm = normalise_address(address_text)
    matches = list(_COUNTY_RE.finditer(norm))
    if not matches:
        return None
    return matches[-1].group(1)


def normalise_eircode(text: str) -> str | None:
    if not text:
        return None
    cleaned = re.sub(r"\s+", "", text.upper())
    return cleaned or None


def eircode_routing_key(eircode: str) -> str | None:
    """First 3 characters of an Eircode — the routing key, a coarse geography."""
    norm = normalise_eircode(eircode)
    if not norm or len(norm) < 3:
        return None
    return norm[:3]


def combine_cro_address(
    address_1: str | None,
    address_2: str | None = None,
    address_3: str | None = None,
    address_4: str | None = None,
) -> str:
    """Concatenate CRO's four address lines into one free-text string."""
    parts = [p for p in (address_1, address_2, address_3, address_4) if p]
    return ", ".join(parts)
