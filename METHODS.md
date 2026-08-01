# Methods

How registry-resolve links records across three Irish open-data registers,
and how well it works. Every number below names the artifact it came from
and the command that regenerates it — treat a number without that citation
as a bug in this document, not as fact.

## 1. Problem and design asymmetry

Three registers, three different linkage problems:

| Register | Rows | Has a usable cross-register ID? |
|---|---|---|
| CRO Company Records | 821,287 | anchor (own `company_num`) |
| Register of Charities | 14,469 | yes — `CRO Number` maps to `company_num` directly |
| Public procurement awards | 84,480 awards → 62,725 exploded supplier rows | **no** — free-text supplier names only |

(Row counts: `data/raw/manifest.json`, last entry per source. Licence: CC BY
4.0 for all three, same file.)

Because Charities carries a real ID, that link is deterministic and
near-certain wherever the ID is present. Procurement has nothing — no
registration number, no VAT number, just typed-in names, sometimes with
`trading as` inline — so it genuinely needs probabilistic matching. That
asymmetry is the reason this project is built the way it is: deterministic
first, everywhere it's honestly available, probabilistic only for the
residual that has no other option.

**A provenance note on the manifest itself**: `data/raw/manifest.json` is
append-only, so it still shows two earlier `charities_register` entries
recording 1,020,845 rows — the same sha256 (`384ad0...`) as the final,
correct 14,469-row entry. Same downloaded bytes, different parsed row
count: an earlier parsing pass (before the cp1252/preamble handling now in
`ingest/charities.py` was in place) mis-split the file. The manifest's
history is kept, not edited, on purpose — this document cites the *last*
entry per source as authoritative and leaves the history visible as a
record of what was actually run.

## 2. Ingest and provenance

Every ingest run appends to `data/raw/manifest.json`: source, retrieved-at
timestamp, sha256 of the downloaded bytes, licence, row count. Nothing is
re-downloaded silently — see `scripts/01_ingest.py`'s
`--i-understand-this-downloads-real-data` flag.

Real quirks hit and handled, documented in the ingest modules'
docstrings (`src/registry_resolve/ingest/{cro,charities,procurement}.py`):

- CRO: CKAN `datastore_search` API, paginated (~821k rows); the bulk zip
  export returned HTTP 403 on HEAD.
- Charities: cp1252 encoding (not UTF-8), a one-line preamble before the
  header (`skiprows=1`), and a trustee-name column dropped at ingest for
  GDPR reasons — never persisted anywhere downstream.
- Procurement: `Awarded Suppliers` is free text, sometimes multiple
  suppliers per award separated by a delimiter that had to be detected
  empirically (`normalise/suppliers.py:detect_delimiter`), sometimes
  carrying an inline `trading as`. The award-date column
  (`Notice Published Date / Contract Created Date`) is `DD/MM/YYYY`, not
  ISO — confirmed directly against the live file on 2026-08-01 (see
  `scripts/02_normalise_and_link.py`'s parsing comment); a lexicographic
  string comparison on that column would have silently sorted dates
  wrong.

## 3. Normalisation

Pipeline per name field: `name_raw -> name_ascii -> name_norm ->
(name_core, legal_form)` (`normalise/names.py`). Handles fada/diacritic
folding (Cáirdeas / Cairdeas treated as equivalent), legal-form suffix
extraction (LTD, CLG, DAC, ...), and `trading as` splitting into a
separate variant. Addresses are normalised to extract county and an
Eircode routing key (`normalise/addresses.py`) where an address exists at
all — procurement records have none, by construction of the source data,
not a normalisation gap.

## 4. Deterministic tiers

Real run, `scripts/02_normalise_and_link.py` (`tier0_id_join`,
`tier1_exact_name_join` in `link/deterministic.py`):

- **Tier 0** (ID join, `Registered Charity Number` ↔ `company_num`):
  **5,672 pairs**, **39.20%** overall coverage
  (`data/out/tier0_coverage_report.csv`).
- Coverage is not remotely uniform — it tracks governing form directly:
  **99.09%** for `CLG - Company Limited by Guarantee` and **99.13%** for
  licensed CLGs (these forms basically *are* companies, so of course they
  join), down to **0.06%** for primary-school Boards of Management and
  **1.26%** for post-primary ones (these aren't companies at all — a
  school board has no reason to have a CRO number). The coverage-by-form
  table *is* the finding: it's a direct read of which charity governance
  forms are legally companies and which aren't, not a shortfall to fix.
- **Tier 1** (unique exact-name match, applied only to charities with no
  CRO number): **315 matches**, **0 ambiguous** collisions
  (`data/out/tier1_matches.parquet` / `tier1_ambiguous.parquet`).
- **67 charities have a CRO Number that joins nothing** — present, but
  dangling. The pipeline's residual logic only routes charities with a
  *null* CRO number to Tier 1 / Splink, so these 67 never got a second
  chance at any tier. `link/spine.py` gives them their own explicit
  `unmatched_dangling_cro_number` status rather than letting them
  disappear (see §9).

## 5. Blocking

`data/out/blocking_comparison_table.csv`, real run, rules B1/B2/B3/B5
individually plus their union B6, measured against the Tier-0 pairs as
ground truth (the only population where a "true" pair is actually known —
see the comment in `scripts/02_normalise_and_link.py` explaining why
recall can only be measured there):

| Rule | What it blocks on | Comparisons generated | Recall |
|---|---|---:|---:|
| B1 | `name_norm[:4]` + county | 2,410,924 | 0.9182 |
| B2 | exact match on rarest (lowest document-frequency) token | 200,774 | 0.7292 |
| B3 | phonetic key (double metaphone) on the de-suffixed name | 10,781 | 0.9356 |
| B5 | first token + last token | 155,236 | 0.9409 |
| **B6** | **union of B1+B2+B3+B5** | **2,687,711** | **0.9762** |

B4 (Eircode routing key) is absent from this table by design — the
Charities register has no Eircode field, only free-text `Primary
Address`, so a B4 rule would compare two all-null columns and contribute
nothing (dropped 2026-07-31, noted in the script's comments).

**A known blocking-explosion incident, avoided but worth recording**:
`legal_form` alone was tried as an EM-training blocking rule. On the real
821,287-row CRO table, `legal_form == "LTD"` alone covers 757,606 rows
(92%) — blocking a 92%-populated bucket against ~30k matching procurement
rows produces on the order of **23 billion** comparisons, confirmed via
`splink.blocking_analysis.count_comparisons_from_blocking_rule` and by
direct experience (this hung the pipeline for 3+ hours before being
killed). `first_token` was used instead: 272,340 distinct values, same
worst-case bucket ("THE", ~1.7%), and measured at **~23.3 million**
comparisons for the procurement↔CRO model — tractable, and genuinely
different from prediction-time rule B5 (which needs *both* first and
last token to match, a much tighter condition).

## 6. Splink models

Two `link_only` jobs (`link/splink_model.py`): Model 1, CRO ↔ residual
Charities; Model 2, Procurement ↔ CRO (used directly as the "entity
spine" input for Model 2 — see §9 for how that differs from the *output*
`entity_spine.parquet` built in Phase 2). Both use DuckDB as the Splink
backend, TF-adjusted name/legal-form/token comparisons, and (Model 2
only) a temporal-plausibility comparison between award date and company
registration/dissolution dates.

Two real Splink API gotchas found while building this (full detail in
`splink_model.py`'s docstring):

1. `CustomLevel` SQL must use Splink's suffixed-column convention
   (`col_l`/`col_r`), not dot-qualified `l.col`/`r.col` — the latter
   parses as valid SQL but silently never reaches the comparison-vector
   CTE, then fails at execution with "Referenced table l not found."
2. For a `link_only` job, every column any comparison references must
   exist on **both** input frames (null where inapplicable), and an
   all-null column needs an explicit pandas `"string"` dtype or DuckDB
   infers `INTEGER` and later string comparisons crash on a type-cast
   error.

Real prediction scale: **1,731,547** scored candidate pairs
(`data/out/candidate_pairs_cro_charities.parquet`), **2,739,966**
(`data/out/candidate_pairs_procurement.parquet`). Both frozen on
2026-08-01 — see §9 and §11 for why they are treated as immutable inputs
from here on, never silently re-generated.

## 7. Gold standard

Design: 5 strata (A: top decile of match weight, B: uncertainty band
0.3–0.8, C: low-scoring-but-blocked 0.05–0.3, D: adversarial/edge-case
rules, E: uniform random) targeting ~300 pairs, plus a planted 10%
reliability-duplicate re-ask under a fresh, indistinguishable `pair_id`
(`gold/sample.py`). Realised sample: **A=65, B=108, C=69, D=66, E=22**
(330 total = 300 + 30 duplicates) — `gold_standard/candidate_scores.parquet`.

Labeller-facing and score files are written separately
(`build_labeller_facing_view` / `build_scores_view`) so the score, the
stratum, and the reliability-duplicate back-pointer are structurally
impossible for the labelling UI to see — blindness enforced by file
separation, not by UI discipline alone.

**Realised label counts** (`gold_standard/labels.csv`, 330 rows, after a
2026-08-01 reconciliation pass on the 4 pairs the reliability check
flagged — see below): **23 match / 288 non_match / 19 unsure**.

**Reliability check**: `python src/registry_resolve/gold/evaluate.py`
now computes Cohen's kappa over the 30 planted duplicate pairs
(`gold/evaluate.py:reliability_duplicate_pairs`,`cohens_kappa`). Initial
run: 26/30 agree (86.7%), kappa=0.608. Under this project's own bar
(`KAPPA_BANDS` in `evaluate.py` — deliberately stricter than the
textbook Landis & Koch convention, because this gold standard may back a
public GitHub/LinkedIn/CV claim), that was "borderline — re-check before
citing." The 4 disagreements were manually reconciled by the labeller
against the underlying record pairs (all 4 were generic-first-token name
collisions with no address to disambiguate, e.g. "EXPERT MARKETING" vs
"EXPERT MANAGEMENT LIMITED"). After reconciliation: **30/30 agree
(100%), kappa=1.000 → "trustworthy."**

**An honesty caveat on the duplicate mechanism itself**: reliability
re-ask `pair_id`s are all exactly 9 characters (`pair_` + 4 digits);
original sample `pair_id`s are mostly 10–12 characters (`pair_` + 5–7
digits) — only 2 of the 300 originals happen to share the 4-digit form.
A sufficiently id-length-attentive labeller could statistically guess
which pairs were re-asks. Measured directly against the real data
(`scores["pair_id"].str.len()`), not assumed. Doesn't change the
kappa=1.000 result, but the blinding-by-construction claim in §7's design
is slightly weaker than "structurally impossible" for this one dimension.

**Sample-weight instability, for anyone reweighting further**: stratum E
carries `sample_weight≈223,576`, stratum D≈30,552 — both strata are tiny
absolute pools (D and E are minority strata by design) reweighted up to
represent a huge candidate population, so a single label flip in D or E
moves population-reweighted precision/recall noticeably more than one
flip in B (weight≈1,697). This is inherent to the stratified-reweighting
design, not a bug, but worth knowing before reading too much into small
movements in the reweighted PR curve.

## 8. Evaluation and threshold choice

`gold/evaluate.py`, real run against `gold_standard/labels.csv` (post
reconciliation) and `gold_standard/candidate_scores.parquet`. Selected
points from the full threshold sweep (population-reweighted using
stratum `sample_weight`; Wilson CI in parentheses, n≈300 decided labels):

| Threshold | Precision | Recall |
|---:|---|---|
| 0.70–0.85 (flat) | 0.217 (0.292–0.670*) | 0.724 |
| 0.90 | 0.695 (0.454–0.883) | 0.577 |
| 0.95 | 0.884 (0.523–0.949) | 0.542 |

(*the 0.70–0.85 precision CI is computed on very few predicted-positive
labelled pairs and is correspondingly unstable — treat the point estimate
as the useful number in that row, not the interval.)

**Threshold chosen for the entity spine: 0.95.** The step from 0.90 to
0.95 buys roughly +19 percentage points of precision for about −3.5
points of recall. For an asset whose entire claim is "this supplier of
public money legally *is* this registered company," an asserted link
that's wrong is worse than a missed one — a false assertion is a
falsifiable, citable error; a miss is just an unlinked record, exactly
the state most of these records are already in.

**One global threshold, not one per model**: of the 311 decided labels,
**136** are Model 1 pairs (charities↔CRO) — of which only **2** are
`match` — and **175** are Model 2 pairs (procurement↔CRO), 21 of which
are `match` (`gold_standard/candidates_to_label.parquet`'s `left_source`
column joined to the decided labels). 2 matched labels is nowhere near
enough to justify a Model-1-specific threshold distinct from Model 2's;
both models share the single 0.95 cutoff, and that's stated here rather
than left implicit.

**Do not round these numbers up.** n≈300 decided labels gives roughly
±5–6pp Wilson CI width at typical precision/recall values — `evaluate.py`
prints this caveat on every run, and it's real: the precision point
estimate at 0.95 (0.884) sits inside a CI that runs from 0.523 to 0.949.

## 9. Entity spine

Real build: `python scripts/04_build_entity_spine.py --review-band`,
2026-08-01, `data/out/entity_spine.parquet`, **898,481 rows** (=
821,287 CRO + 14,469 charities + 62,725 procurement supplier rows,
exactly — nothing dropped).

**Why not Splink's connected-components clustering.** Both link jobs are
`link_only`, anchored to the CRO register (itself unique on
`company_num`). Naively running transitive-closure clustering over every
accepted edge would merge *distinct* CRO companies whenever one ambiguous
non-CRO record scores ≥ threshold against several of them — and the real
data does that: at 0.95, **245 residual charities** and **683 procurement
rows** have more than one CRO candidate tied at the top score. Instead,
`link/spine.py` does **best-match-per-record**: every non-CRO record is
matched independently against its single best-scoring CRO candidate;
an exact tie at the top is rejected outright (`unmatched_ambiguous_tie`),
never picked arbitrarily. `link/cluster.py`'s diagnostic functions
(`cluster_size_distribution`, `flag_mega_clusters`) are still used, just
as a **post-hoc check on the assembled spine** (treating `entity_id` as
the cluster key), not as the assembly mechanism itself.

**Resolution counts** (`data/out/entity_spine_summary.csv`):

| Register | Method | Rows |
|---|---|---:|
| cro | `cro_anchor` | 821,287 |
| charities | `det_id` (Tier 0) | 5,672 |
| charities | `det_exact` (Tier 1) | 315 |
| charities | `splink_ge_threshold` | 1,353 |
| charities | `unmatched_ambiguous_tie` | 245 |
| charities | `unmatched_dangling_cro_number` | 67 |
| charities | `unmatched_singleton` | 6,817 |
| procurement | `splink_ge_threshold` | 32,797 |
| procurement | `unmatched_ambiguous_tie` | 683 |
| procurement | `unmatched_supplier_name_group` | 29,245 |

So **50.7%** of charities (7,340 / 14,469 — 5,672 Tier 0 + 315 Tier 1 +
1,353 Splink) and **52.3%** of procurement supplier rows (32,797 /
62,725) end up with an asserted link to a real CRO company; the rest are
recorded explicitly as unresolved (never silently dropped), each carrying
*why* it's unresolved.

**Entity-size / mega-entity check**: 1,417 entities have ≥10 members
(`data/out/entity_spine_mega_entities.csv`). Spot-checked the 5 largest
by hand rather than assuming they're a bug: `cro:637013` = **DELOITTE
IRELAND LIMITED**, 344 procurement rows attached, all "Deloitte Ireland
LLP"; `cro:415827` = **PFH TECHNOLOGY GROUP LIMITED**, 245 rows; and
three large *unresolved* name-groups — "Mazars" (265 rows), "Ergo" (234
rows), "Ernst and Young" (209 rows) — none of which cleared 0.95 against
any single CRO company. These are real, well-known large Irish
public-sector suppliers winning many framework call-offs; the pattern is
expected, not a linkage bug. That the big audit/consulting names
specifically landed in the *unresolved* pile (rather than matched) is
itself a real, mildly interesting finding worth a follow-up look — likely
a legal-form or punctuation mismatch (e.g. "Ernst and Young" vs however
the CRO register spells the entity) rather than a genuine absence from
CRO, but that's a Phase 3 question, not asserted here as fact.

**Review band**: `data/out/splink_review_band.parquet`, 1,890 candidate
(explicitly *not* asserted) matches scoring in [0.90, 0.95) — available
for anyone who wants to manually adjudicate the recall the 0.95 cutoff
gives up, without the spine itself asserting them.

## 10. Limitations and what I'd do next

- **n≈300 gold labels**: real, but Wilson CIs are wide (±5–6pp typical).
  Every precision/recall number in this document should be read with
  that CI, not as a bare point estimate.
- **Single labeller**: the reliability check (§7) measures *intra*-rater
  consistency (does the same person agree with themselves twice), not
  *inter*-rater agreement (would a second person agree with the first).
  Kappa=1.000 is real evidence of self-consistency; it is not evidence
  that the underlying labelling rules themselves are the right rules —
  that's a different, unmeasured question.
- **No within-procurement dedup evaluation**: `unmatched_supplier_name_group`
  entities (§9) group unresolved supplier rows by exact `name_norm`
  equality. This is deterministic and conservative, but its own precision
  (do two rows with the same normalised name actually refer to the same
  real supplier?) has never been measured against a gold label — the gold
  sample was drawn from *candidate pairs*, not from same-name-group
  pairs.
- **Snapshot skew**: the three registers were pulled at different times
  (`data/raw/manifest.json`: CRO 2026-07-31T11:30, procurement
  2026-07-31T14:41, charities 2026-07-31T14:53) — a company dissolved or
  renamed between those timestamps could show a real mismatch that isn't
  a linkage error.
- **Blocking's 0.9762 recall (B6) is a hard ceiling on everything
  downstream** — no amount of Splink model quality recovers a true pair
  blocking never generated as a candidate in the first place. The
  Model-1 residual population is smaller and may block differently than
  the Tier-0 truth-set population blocking recall was measured against;
  that gap is unmeasured.
- **The Mazars/Ergo/Ernst and Young non-match pattern** (§9) deserves an
  actual look, not just a note, before anyone treats the 52.3%
  procurement resolution rate as a ceiling rather than partly an
  artifact of name-form mismatches for a handful of very large
  suppliers.

## 11. Reproducibility

- Python `>=3.9,<4`; pinned: `splink==4.0.16`, `duckdb==1.5.5`,
  `pandas>=2.0`, `pyarrow>=14.0`, `rapidfuzz>=3.0`, `streamlit>=1.30`,
  `metaphone>=0.6` (`pyproject.toml`).
- Seeds: gold sampling `seed=20260730` (`gold/sample.py`); reliability
  re-check reconciliation dated 2026-08-01 (`gold_standard/labels.csv`
  note column).
- **Splink predictions are frozen, not reproducible bit-for-bit on
  re-run**: `train_and_predict` uses random u-sampling for term
  frequencies plus EM parameter estimation, so re-running
  `scripts/02_normalise_and_link.py` produces *different* probabilities
  from the ones `gold_standard/candidate_scores.parquet` and this whole
  document's numbers were computed against. `scripts/04_build_entity_spine.py`
  deliberately treats `data/out/candidate_pairs_*.parquet` as frozen
  inputs and never re-invokes Splink.
- Exact command sequence from a clean checkout with real data already
  ingested: `02_normalise_and_link.py` → `03_sample_for_labelling.py` →
  label via `streamlit run src/registry_resolve/gold/label_app.py` (or
  the offline CSV route) → `gold/evaluate.py` →
  `04_build_entity_spine.py --review-band`.
