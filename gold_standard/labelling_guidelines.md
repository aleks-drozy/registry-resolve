# Gold-standard labelling guidelines

**STATUS: DRAFT — PENDING ALEX'S SIGN-OFF.** These are proposed starting
rules drafted by the implementer per the project plan. They are not
final — read them, amend anything you disagree with, and only then start
labelling. If you change a rule mid-flight after labelling has started,
the pairs already decided under the OLD rule must be re-labelled under the
new one — don't let the ruleset silently drift under you.

## What you're labelling

Each row is a candidate PAIR: one record from the Charities Register (or a
procurement-award supplier name) on one side, one CRO company record (or
entity-spine candidate) on the other. You are answering one question only:

> **Do these two records refer to the same real-world legal entity?**

You do **not** see the model's score. That's deliberate — a suggested or
colour-coded label would contaminate the evaluation and make any precision
number meaningless. Judge each pair only on the fields shown.

## The three labels

- **`match`** — same registered legal entity.
- **`non_match`** — different legal entities (even if related, similar, or
  confusingly named).
- **`unsure`** — you genuinely cannot tell from the information shown.
  `unsure` pairs are excluded from precision/recall but are always reported
  as a count, never silently dropped.

## Proposed starting rules

1. **Same registered legal entity → `match`.**
   Obvious case: same CRO company number, same charity, or the CRO record
   plainly is the charity/supplier under its formal registration.

2. **Trading name of the same registered entity → `match`.**
   E.g. "emagine Expertise Ltd trading as emagine" against a CRO record for
   "EMAGINE EXPERTISE LIMITED" — same entity, one side just uses the
   trading name.

3. **Entity after a name change → `match`.**
   If the CRO record shows a `company_name_eff_date` indicating a rename,
   and the other side's name matches either the old or new name for the
   same company number, treat as a match.

4. **Parent vs subsidiary → `non_match`.**
   "X HOLDINGS LIMITED" and "X OPERATIONS LIMITED" are related but distinct
   legal entities. Do not match them even if they clearly share ownership —
   the question is legal identity, not corporate-group membership.

5. **Two charities sharing an address but distinct RCNs → `non_match`.**
   A shared premises (e.g. two charities registered at the same community
   centre) is not evidence of being the same entity.

6. **Genuinely ambiguous / insufficient information → `unsure`.**
   Don't guess. If the name is generic (e.g. "COMMUNITY SERVICES LIMITED")
   and nothing else disambiguates it, mark `unsure` rather than picking a
   side.

## Things that are NOT disqualifying on their own

- Different legal-form suffix alone (LTD vs CLG) is not automatic
  non-match — some organisations do change form, and normalisation errors
  happen. Look at the rest of the record.
- Minor spelling/OCR-style differences, fada/diacritic differences
  (Cáirdeas vs Cairdeas), and word-order differences are not automatic
  non-matches.
- A missing field on one side (procurement records have no address at all)
  is not evidence either way — judge on what IS present.

## Reliability check

A small fraction (~10%) of pairs are deliberately re-shown later in the
queue as duplicates, under a different `pair_id`, so intra-rater agreement
(Cohen's kappa) can be measured. You won't be told which ones — that's the
point. Don't try to remember exact answers pair-to-pair; just judge each
one consistently against these rules.

## Sign-off

- [ ] Alex has read and either approved or amended each rule above.
- [ ] Any amendments are dated and noted here before labelling begins.
- [ ] This file's version at the time labelling starts is the version that
      governs — note the date labelling started: `____________`.

### Amendment log

_(Add dated entries here if rules change before or during labelling.)_
