"""Splink 4.0.16 model configuration for the two residual link jobs.

Model 1: CRO <-> Charities residual (charities with no CRO number, or an
ambiguous Tier-1 name collision). Rich features: name, legal form, address
tokens/county, eircode.

Model 2: Procurement supplier <-> entity spine. Name-only plus weak
structural signals: temporal plausibility (an award cannot predate
incorporation, and an award long after dissolution is a red flag). No
address comparison — procurement carries no address field at all, so this
model must be null-tolerant by construction, not by accident.

``term_frequency_adjustments=True`` on the name comparisons is
non-negotiable per the plan: "IRELAND", "SERVICES", "GROUP", "LIMITED",
"DUBLIN" are ubiquitous tokens and unadjusted weights would be garbage.

All class/function names below were checked directly against the installed
splink==4.0.16 package on 2026-07-30 (see link/blocking.py's module
docstring for the same verification note) rather than trusted from memory.

IMPORTANT for whoever wires this up against real data: for a ``link_only``
job, Splink concatenates ALL input frames into one union'd table before
blocking/comparing. That means every column referenced by ANY comparison —
including ``award_date`` / ``company_reg_date`` / ``comp_dissolved_date``
used only by the temporal-plausibility comparison — must exist on BOTH
input frames, present as null on whichever side it doesn't semantically
apply to. Confirmed by actually running this end-to-end
(tests/unit/test_link_splink_model.py): omitting the column on one side
fails at the very first training call with "Referenced column ... not found
in FROM clause", not at settings-build time.

A second, related gotcha: if such a column is entirely null on one side (a
realistic case -- e.g. no procurement award has a company_reg_date because
that column simply doesn't exist on that side), pandas/DuckDB can infer its
type as INTEGER instead of VARCHAR, and the temporal comparison then fails
with "Cannot compare values of type VARCHAR and type INTEGER". Force the
pandas nullable ``"string"`` dtype on any such column
(``pd.array([None, ...], dtype="string")``) before handing frames to the
Linker.
"""

from __future__ import annotations

from typing import Any

from splink import SettingsCreator, block_on
from splink.comparison_level_library import CustomLevel, ElseLevel
from splink.comparison_library import (
    CustomComparison,
    ExactMatch,
    JaccardAtThresholds,
    NameComparison,
)

# --- blocking rules used at *prediction* time (as opposed to the B1-B6
# comparison exercise in link/blocking.py, which evaluates candidate rules
# before committing to any of them). Splink unions multiple rules in this
# list automatically when generating candidate pairs, which is how B6
# ("union of B1-B5") is realised at prediction time without a raw OR string.


def blocking_rules_cro_charities() -> list:
    # B4 (block_on("eircode_routing_key")) is intentionally absent from this
    # model: the charities register has no eircode field at all (only a
    # free-text "Primary Address"), so an eircode blocking rule has nothing
    # to key on for the charities side. Decision 2026-07-31: drop the rule
    # for CRO<->Charities rather than regex-mine eircodes out of free text —
    # it is one of six rules and not worth the fragile extraction work.
    return [
        block_on("name_prefix4", "county"),  # B1
        block_on("rarest_token"),  # B2
        block_on("phonetic_key"),  # B3
        block_on("first_token", "last_token"),  # B5
    ]


def blocking_rules_procurement() -> list:
    # No county/eircode on the procurement side -> B1/B4 are not usable here.
    return [
        block_on("rarest_token"),  # B2
        block_on("phonetic_key"),  # B3
        block_on("first_token", "last_token"),  # B5
    ]


# --- comparisons -------------------------------------------------------------


def _name_comparison() -> NameComparison:
    # dmeta_col_name must be an array-of-codes column (see
    # link/blocking.add_phonetic_key_array) -- distinct from the scalar
    # "phonetic_key" column used for blocking.
    return NameComparison("name_norm", dmeta_col_name="phonetic_key_arr").configure(
        term_frequency_adjustments=True
    )


def _name_core_jaccard_comparison() -> JaccardAtThresholds:
    # Token-set / word-order-robust comparison, e.g. "IRELAND SERVICES LTD"
    # vs "SERVICES IRELAND LTD" or partial-abbreviation cases the
    # Jaro-Winkler-based NameComparison alone would under-score.
    return JaccardAtThresholds("name_core", score_threshold_or_thresholds=[0.9, 0.7]).configure(
        term_frequency_adjustments=True
    )


def _legal_form_comparison() -> ExactMatch:
    return ExactMatch("legal_form")


def _eircode_comparison() -> CustomComparison:
    """Exact eircode match, partial (routing-key) match, else — null-aware.

    CustomLevel SQL must use Splink's suffixed-column convention
    (``col_l`` / ``col_r``), NOT dot-qualified ``l.col`` / ``r.col`` — the
    latter looks plausible (it's valid SQL and matches the docstring's own
    join-condition style elsewhere) but Splink detects which raw columns a
    CustomComparison needs by scanning for the ``_l``/``_r`` suffix pattern;
    a dot-qualified reference is invisible to that scan, the column never
    gets pulled into the comparison-vector CTE, and the query fails at
    execution time with "Referenced table l not found" — confirmed by
    actually running this against installed splink==4.0.16.
    """
    return CustomComparison(
        output_column_name="eircode",
        comparison_description="Eircode exact / routing-key partial match",
        comparison_levels=[
            CustomLevel(
                "eircode_l is null or eircode_r is null",
                label_for_charts="null",
            ).configure(is_null_level=True),
            CustomLevel("eircode_l = eircode_r", label_for_charts="exact match"),
            CustomLevel(
                "eircode_routing_key_l = eircode_routing_key_r",
                label_for_charts="routing key (partial) match",
            ),
            ElseLevel(),
        ],
    )


def _temporal_plausibility_comparison() -> CustomComparison:
    """Procurement-only: award date vs incorporation/dissolution date.

    Assumes ISO 'YYYY-MM-DD' date strings (as produced by the CRO ingest and
    the procurement 'Notice Published Date' field) so lexicographic string
    comparison in SQL is date-correct; this is documented rather than
    silently relied on.
    """
    return CustomComparison(
        output_column_name="temporal_plausibility",
        comparison_description="Award date vs CRO incorporation/dissolution window",
        comparison_levels=[
            CustomLevel(
                "award_date_l is null or company_reg_date_r is null",
                label_for_charts="null / unknown dates",
            ).configure(is_null_level=True),
            CustomLevel(
                "award_date_l >= company_reg_date_r "
                "and (comp_dissolved_date_r is null or award_date_l <= comp_dissolved_date_r)",
                label_for_charts="plausible (within incorporation window)",
            ),
            CustomLevel(
                "award_date_l < company_reg_date_r "
                "or (comp_dissolved_date_r is not null and award_date_l > comp_dissolved_date_r)",
                label_for_charts="implausible (outside incorporation window)",
            ),
            ElseLevel(),
        ],
    )


# --- settings ------------------------------------------------------------


def build_settings_cro_charities(
    probability_two_random_records_match: float = 0.0001,
) -> SettingsCreator:
    return SettingsCreator(
        link_type="link_only",
        unique_id_column_name="unique_id",
        probability_two_random_records_match=probability_two_random_records_match,
        comparisons=[
            _name_comparison(),
            _name_core_jaccard_comparison(),
            _legal_form_comparison(),
            _eircode_comparison(),
        ],
        blocking_rules_to_generate_predictions=blocking_rules_cro_charities(),
        retain_intermediate_calculation_columns=True,
    )


def build_settings_procurement(
    probability_two_random_records_match: float = 0.0001,
) -> SettingsCreator:
    return SettingsCreator(
        link_type="link_only",
        unique_id_column_name="unique_id",
        probability_two_random_records_match=probability_two_random_records_match,
        comparisons=[
            _name_comparison(),
            _name_core_jaccard_comparison(),
            _legal_form_comparison(),
            _temporal_plausibility_comparison(),
        ],
        blocking_rules_to_generate_predictions=blocking_rules_procurement(),
        retain_intermediate_calculation_columns=True,
    )


# --- training / predict orchestration ---------------------------------------


def train_and_predict(
    linker: Any,
    em_blocking_rules: list | None = None,
    u_max_pairs: float = 1e7,
) -> Any:
    """Run the standard Splink training recipe and return scored predictions.

    Deterministic-rule seeded probability estimate, u-training via random
    sampling, then EM on blocking rules DIFFERENT from the prediction rules
    (per the plan — reusing the same rules for EM as for prediction biases
    the u-probabilities). No threshold is applied here — that is chosen
    later from the labelled data, never hardcoded.

    The default EM blocking rule is ``first_token``, not ``legal_form``.
    ``legal_form`` looked like a reasonable "different from the prediction
    rules" choice on paper, but on the real 821,287-row CRO table it is
    catastrophically non-selective: "LTD" alone covers 92% of all companies,
    so blocking on it pairs that one bucket against tens of thousands of
    procurement/charity rows -- tens of BILLIONS of comparisons, confirmed
    via ``splink.blocking_analysis.count_comparisons_from_blocking_rule``
    (this is what hung the real pipeline run for 3+ hours before it was
    killed). ``first_token`` has 272,340 distinct values with a worst-case
    bucket of ~1.7% ("THE") and measures at a tractable ~23M comparisons on
    the real data -- and it is still a genuinely different, looser rule than
    prediction rule B5 (``first_token`` + ``last_token`` together), not a
    reuse of it.
    """
    linker.training.estimate_probability_two_random_records_match(
        deterministic_matching_rules=em_blocking_rules or [],
        recall=0.9,
    )
    linker.training.estimate_u_using_random_sampling(max_pairs=u_max_pairs)

    em_rules = em_blocking_rules or [block_on("first_token")]
    for rule in em_rules:
        linker.training.estimate_parameters_using_expectation_maximisation(rule)

    predictions = linker.inference.predict()
    return predictions
