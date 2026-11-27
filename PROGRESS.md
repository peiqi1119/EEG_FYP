# Implementation progress

Updated: 2026-11-28. Aggregate project status only; participant-level research
records, source documents and the detailed implementation tracker remain local.

## Completed

- Collected 22 participants (11 female, 11 male): 352 formal trials, eight objects
  in each of two conditions per participant; 176 trials per condition.
- Extracted 2,112 questionnaire ratings with source-cell audit records.
- Inventoried exports and checked duplicate copies without deleting originals.
- Implemented EEG/questionnaire matching with private, hash-bound corrections.
- Confirmed 128 Hz sampling and exact selection of the 14 EEG channels.
- Applied actual marker timing to 336 trials and investigator-confirmed nominal
  reference 0-4 s / touch 4-14 s timing to 16 trials.
- Tested and applied full-record 1-45 Hz filtering to all 352 formal trials.
- Implemented exploratory quality screening and an optional local review UI.
- Set the active policy to retain all 352 trials without quality-based exclusion
  or time masking. Earlier subset experiments are historical diagnostics only.
- Extracted 140 reference, 140 touch and 140 touch-minus-reference spectral
  values per trial, all finite, with separate metadata and provenance hashes.
- Verified calculation behaviour with synthetic signals and saved-output checks.

## Current limitations

- Filtering is not validated artifact repair or artifact-free certification.
- 303 trials trigger an amplitude warning in at least one exploratory screening
  setting. This is not a count of proven unusable trials; all remain included.
- Some pilot reference periods show unresolved disturbances, which may affect
  reference-subtracted features. Quality flags are not affective labels.
- Sixteen trials use protocol-based timing rather than recorded contact markers.
- Full questionnaire source verification and the final feature/rating join are
  pending. Zero parsing issues does not establish complete source verification.
- Complete and balanced trial counts do not guarantee unbiased inference.

## Next steps

1. Verify questionnaire extraction and freeze participant/trial mappings.
2. Join features to the six ratings one-to-one, keeping metadata and quality
   warnings separate from the 140 primary EEG predictor columns.
3. Freeze dataset/schema/configuration hashes and document limitations.
4. Implement descriptive/statistical analysis and participant-independent ML;
   neither statistics nor ML has run yet.

## Reproducibility and privacy

Run `python -m unittest discover -s tests -v` after installing the pinned
requirements. There are 49 tests covering extraction, matching, timing,
filtering, interval handling, quality screening and spectral calculations.

Real rating confirmations load from ignored
`data/rating_confirmations_private.json`; a checkout without private inputs has
no such confirmations and does not automatically accept annotated ratings.
Public tests use synthetic responses, not participant questionnaire responses.

The repository contains code, tests, the UI template and aggregate documentation.
Raw data, questionnaire documents, the Word report, local environments, private
corrections, detailed notes and derived research outputs are not uploaded.
