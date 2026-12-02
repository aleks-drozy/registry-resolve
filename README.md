# registry-resolve

**How it was built:** Directed by Aleksandrs Drozdovs. Designed and built with Claude Code. Tests decide when it is done.

Entity resolution across three Irish open-data registers: **CRO Company
Records**, the **Register of Charities**, and **public procurement contract
awards**. Deterministic ID/name joins first, Splink probabilistic matching
for the residual, human-adjudicated gold standard for evaluation.

> **STATUS (2026-08-01): the full pipeline has run on real data, end to
> end.** Real data is ingested, deterministically linked, Splink-scored at
> full scale, gold-labelled (330 real human labels, reconciled to Cohen's
> kappa = 1.000), evaluated for real precision/recall, and assembled into a
> final `data/out/entity_spine.parquet` (898,481 rows). A read-only
> Streamlit explorer exists. **For every number, always prefer
> [`METHODS.md`](METHODS.md) over this file**: it cites the exact artifact
> and command behind each figure; this README is a map, not the source of
> truth.

## What this is

Two of the three registers have a real ID join available (`CRO Number` on
the Charities Register maps straight to `company_num` on CRO), so those get
linked deterministically first. Procurement award data has **no supplier
identifier at all**, just free-text names, sometimes with `trading as`
inline, so that side genuinely needs probabilistic matching; Splink isn't
decorative here, it's the only option. That asymmetry is the project's
whole reason for existing, and it's verified against the live data (see
[Data sources](#data-sources) below and `METHODS.md` §1), not assumed.

## What's built

| Area | Where | Status |
|---|---|---|
| Provenance manifest (append-only, sha256 + licence + snapshot date per source) | `src/registry_resolve/ingest/manifest.py` | ✅ tested, ✅ real (`data/raw/manifest.json`) |
| Ingest loaders (CRO via CKAN API, Charities CSV, Procurement CSV) | `src/registry_resolve/ingest/{cro,charities,procurement}.py` | ✅ tested, ✅ real: 821,287 / 14,469 / 84,480 rows ingested |
| Name / address / supplier normalisation | `src/registry_resolve/normalise/{names,addresses,suppliers}.py` | ✅ tested, ✅ run on all real data |
| Deterministic Tier-0 (ID join) + Tier-1 (unique exact-name) linking | `src/registry_resolve/link/deterministic.py` | ✅ tested, ✅ real: 5,672 + 315 matches |
| Blocking rules B1–B6 + recall table | `src/registry_resolve/link/blocking.py` | ✅ tested, ✅ real: B6 recall 0.9762 |
| Splink models (two link jobs: CRO↔Charities, Procurement↔CRO) | `link/splink_model.py`, `link/cluster.py` | ✅ tested, ✅ real: 1.73M + 2.74M scored pairs, **frozen** (see `METHODS.md` §11 for why re-running `scripts/02` would silently invalidate every number below) |
| Stratified gold-standard sampler + reliability duplicates | `src/registry_resolve/gold/sample.py` | ✅ tested, ✅ real: 330-row sample (300 + 30 planted re-asks) |
| Streamlit blind-labelling app | `src/registry_resolve/gold/label_app.py` | ✅ tested, ✅ used: `gold_standard/labels.csv` has 330 real labels |
| Precision/recall/PR-curve/Wilson-CI/Cohen's-kappa evaluation harness | `src/registry_resolve/gold/evaluate.py` | ✅ tested, ✅ real: kappa=1.000, PR curve computed (see `METHODS.md` §7–8) |
| Entity spine builder (best-match-per-record, not naive clustering) | `src/registry_resolve/link/spine.py`, `scripts/04_build_entity_spine.py` | ✅ tested, ✅ real: `data/out/entity_spine.parquet`, 898,481 rows |
| Read-only Streamlit entity explorer (lookup / resolution overview / match quality) | `src/registry_resolve/explore/app.py` | ✅ tested, ✅ manually verified in-browser against real data |
| Orchestration scripts | `scripts/01_ingest.py` … `04_build_entity_spine.py` | scripts 01–02 not further unit tested (glue over real data); 04 has its own orchestration test suite |

**224 unit tests, all passing** (`pytest`), a mix of synthetic-fixture
tests (safe to run anytime) and orchestration tests that exercise the real
script entry points against tiny synthetic data.

```
pip install -e ".[dev]"
pytest
```

## What is NOT built / NOT done

- **Two real findings flagged for a follow-up look, not yet resolved**
  (both in `METHODS.md` §9–10): (1) several very large, real, well-known
  suppliers (Mazars, Ergo, Ernst and Young) did not resolve to a CRO
  company at the 0.95 threshold, likely a name-form mismatch worth
  chasing, not asserted as fact; (2) the `unmatched_supplier_name_group`
  entities' own precision (do same-name procurement rows actually share a
  real supplier?) has never been checked against a gold label.
- **No within-procurement dedup evaluation** and **no inter-rater
  reliability** (only intra-rater: one labeller, checked against
  themselves), both listed as real, unmeasured limitations in
  `METHODS.md` §10, not silently glossed over.

## Data sources

| Source | Licence | Access | Real ingest completed |
|---|---|---|---|
| CRO Company Records | CC BY 4.0 | CKAN `datastore_search` API | 2026-07-31, 821,287 rows |
| Register of Charities | CC BY 4.0 | Direct CSV download | 2026-07-31, 14,469 rows (cp1252, 1-line preamble) |
| Public Procurement (eTenders/OGP) | CC BY 4.0 | Direct CSV download | 2026-07-31, 84,480 awards → 62,725 exploded supplier rows |

Full source URLs, exact column lists, and every documented quirk (preamble
lines, `skiprows=1`, cp1252 encoding, the `DD/MM/YYYY` award-date format,
the OpenTender CC BY-NC-SA licence trap avoided) are in the module
docstrings of `src/registry_resolve/ingest/{cro,charities,procurement}.py`
and in `METHODS.md` §1–2.

## Two real Splink API gotchas found while building this

Documented in `src/registry_resolve/link/splink_model.py`'s module
docstring and `METHODS.md` §6:

1. `CustomLevel` SQL must use Splink's suffixed-column convention
   (`col_l` / `col_r`), not dot-qualified `l.col` / `r.col`: the latter
   looks like valid SQL but silently fails to get pulled into the
   comparison-vector CTE, then errors at execution time with "Referenced
   table l not found."
2. For a `link_only` job, every column any comparison references must
   exist on **both** input frames (null where inapplicable), because Splink
   concatenates all input frames into one union'd table before blocking.
   An all-null column also needs an explicit pandas `"string"` dtype, or
   DuckDB infers `INTEGER` and later string comparisons blow up with a
   type-cast error.

## Running it yourself

The pipeline has already been run against real data once: steps 3-6
below are safe to re-run against the existing frozen outputs (they read,
they don't re-invoke Splink). Step 1–2 (real downloads / real Splink
training) are **not** idempotent-safe to blindly re-run: re-running
`scripts/02_normalise_and_link.py` produces *different* Splink
probabilities (random u-sampling + EM), which would silently orphan
`gold_standard/candidate_scores.parquet` and invalidate every number in
`METHODS.md`. Don't re-run it without reading `METHODS.md` §11 first.

1. **Ingest** (already done; re-run only deliberately):
   ```
   python scripts/01_ingest.py --source all --i-understand-this-downloads-real-data
   ```
2. **Normalise + link** (already done; frozen, see caveat above):
   ```
   python scripts/02_normalise_and_link.py
   ```
3. **Sample for labelling** (already done):
   ```
   python scripts/03_sample_for_labelling.py
   ```
4. **Label** (330 real labels already collected):
   ```
   streamlit run src/registry_resolve/gold/label_app.py
   ```
5. **Evaluate** (safe to re-run anytime: reads `labels.csv` + frozen scores):
   ```
   python src/registry_resolve/gold/evaluate.py
   ```
6. **Build the entity spine** (safe to re-run anytime: reads frozen
   predictions, never re-invokes Splink):
   ```
   python scripts/04_build_entity_spine.py --review-band
   ```
7. **Explore it**:
   ```
   streamlit run src/registry_resolve/explore/app.py
   ```

## Repo layout

```
src/registry_resolve/
  ingest/       cro.py, charities.py, procurement.py, manifest.py
  normalise/    names.py, addresses.py, suppliers.py
  link/         deterministic.py, blocking.py, splink_model.py, cluster.py, spine.py
  gold/         sample.py, label_app.py, evaluate.py
  explore/      app.py                      -- read-only Streamlit explorer
scripts/        01_ingest.py, 02_normalise_and_link.py,
                03_sample_for_labelling.py, 04_build_entity_spine.py
gold_standard/  labelling_guidelines.md (signed off), labels.csv (330 real rows)
METHODS.md      full methodology + every real number, cited
tests/          unit/ (224 tests), fixtures/ (synthetic, clearly marked)
data/           raw/ interim/ out/  -- real data, gitignored
```

## Stack

Python 3.11, `splink==4.0.16`, `duckdb==1.5.5`, pandas, pyarrow, streamlit,
rapidfuzz, metaphone. See `pyproject.toml` for the full pinned list.

## Licence

Code: MIT (see `LICENSE`).

Data: CRO Company Records, the Register of Charities, and public
procurement award data are each published under **CC BY 4.0** by their
respective sources (the Companies Registration Office, the Charities
Regulatory Authority, and the Office of Government Procurement / eTenders);
see `data/raw/manifest.json` for exact retrieval dates and licence per
source. `gold_standard/labels.csv` contains a 330-row sample of real
normalised names and public register identifiers derived from that data,
redistributed here under the same CC BY 4.0 terms; attribution is to the
three sources above.
