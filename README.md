# EEG FYP

An EEG processing and analysis project for the final-year project (FYP).

## Current analysis population: all collected trials

The user explicitly chose to retain **all 352 formal trials from 22 participants**:
176 blindfolded and 176 eyes-open. The earlier 66-trial automated subset is now
a historical diagnostic, **not the default analysis set**.

```bash
python main.py prepare-all-data
```

The current manifest is
[all_trials_private.csv](data/derived/all_data_analysis_v1/all_trials_private.csv),
with complete marker/confirmed-nominal reference and touch intervals, and
[ALL_DATA_REPORT.md](data/derived/all_data_analysis_v1/ALL_DATA_REPORT.md).
[ACTIVE_ANALYSIS.json](data/derived/ACTIVE_ANALYSIS.json) records this selection
and its hashes. Spectral feature extraction has completed for all 352 trials.
Quality flags are warning metadata only: no trial or time section
is excluded under this version. Duplicate exports and long post-stop context
are not extra formal trials.

This is **filter-only preprocessing, not artifact-free certification or artifact
repair**. Flagged and uncertain recordings remain included without being labelled
clean. Contamination can affect EEG features and conclusions; balanced counts
alone do not establish valid inference. Report the limitations and preprocessing
sensitivity. No statistics or ML have been run. All 49 tests pass.

## Spectral features: completed for all 352 trials

```bash
python main.py extract-eeg-features
```

Uses the active all-data pointer, verifies input hashes, and refuses to overwrite
a nonempty output directory. For a repeat run, provide a fresh `--output` path.
The [feature report](data/derived/eeg_features_all_data_v1/FEATURE_REPORT.md)
documents 140 reference, 140 touch and 140 touch-minus-reference features per
trial. Only the 140 difference columns are planned primary EEG predictors;
IDs, conditions, object codes and quality flags are separate metadata.
No questionnaire ratings have been joined and no dataset freeze is declared.

Welch settings: 128 Hz, 2 s periodic Hann, 50% overlap, nfft 256, constant
detrending, one-sided mean density. Band power uses trapezoidal integration
over delta 1-4, theta 4-8, alpha 8-13, beta 13-30 and gamma 30-45 Hz;
relative power uses integrated 1-45 Hz as denominator. Absolute power is in
microvolts squared. Disjoint intervals are never concatenated; their PSDs are
weighted by Welch window counts. See the
[SciPy Welch reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html).
Tests cover known sine power, mixtures, units/scaling, DC offsets, shared band
endpoints, gap handling, window counts and failure without silent imputation.

## Repository status

Questionnaire extraction, read-only EEG inventory/matching and preliminary
raw-signal screening, full-dataset provisional filtering and alternative
selection manifests and spectral features are implemented through `main.py`.
The active all-data policy is described above; validated artifact-free cleaning,
statistics and modelling are not yet implemented. See
[the aggregate progress summary](PROGRESS.md) for progress. The detailed
implementation tracker stays local because it includes participant-level notes.

## Project layout

```text
.
├── main.py          # Questionnaire extraction and EEG audit commands
├── eeg_audit.py     # Read-only inventory and provisional trial matching
├── eeg_quality.py   # Raw-signal screen and review plots; no auto-exclusion
├── eeg_pilot.py     # Initial filter response/context checks and comparisons
├── tests/           # Extraction validation tests
├── preprocessing/   # EEG preprocessing code and notes
├── features/        # Feature extraction code and notes
├── data/            # Local recordings/questionnaires (not committed)
├── processed_eeg/   # Local processed data (not committed)
└── results/         # Local generated outputs (not committed)
```

## Privacy and data handling

Raw EEG recordings and questionnaire documents are intentionally excluded from
Git with `.gitignore`. Do not commit participant-identifying information or
research data to a public repository. Store approved datasets separately and
document how collaborators can obtain them through the appropriate controlled
channel.

Source-specific rating confirmations are loaded from ignored local
`data/rating_confirmations_private.json`, not embedded in public source code.
The Word report and detailed implementation tracker also remain local. Links
to private generated outputs work only on an authorised local checkout.

## Local setup

1. Create and activate a Python virtual environment.
2. The current extractor uses only the Python standard library and was tested
   with Python 3.12.10. No third-party packages are required for this step.
3. Run:

   ```bash
   python main.py extract-questionnaires
   ```

The default input is `data/questionnaire/`; outputs go to
`data/derived/questionnaires/`, which is ignored by Git. Originals are not
modified. Output includes trial ratings, a cell-level source audit, a private
participant-to-document mapping, extraction issues and a JSON summary. Source
paths can contain participant names: these outputs are private, not anonymous
public releases.

Existing output directories must be empty. To preserve an earlier extraction,
choose a new ignored output directory:

```bash
python main.py extract-questionnaires --output data/derived/questionnaires_v2
python -m unittest discover -s tests -v
```

An exit code of 1 means files were generated but issues require review; 2 means
the command could not complete. Invalid/missing ratings stay blank, never zero.
The initial extraction flagged one annotated rating; the investigator confirmed
it as 4. The source-specific confirmation is recorded in the extractor and the
cell audit preserves the original text. The corrected extraction is in
`data/derived/questionnaires_v2/`; the earlier output is retained for comparison.
All 2,112 cells now parse with zero extraction issues. Parsed
ratings are not yet fully manually verified or matched to EEG. Trial order follows
document sequence within each condition, independently of object identity.
Participant IDs are assigned by sorted relative document path; freeze the
private mapping before EEG matching, as adding/renaming inputs can change IDs.

## EEG export audit

```bash
python main.py audit-eeg --output data/derived/eeg_audit_next
```

This uses the corrected questionnaire output in
`data/derived/questionnaires_v2/` and raw exports in `data/raw_eeg/` by default.
It hashes all exports, compares numbered copies with non-copy originals, checks
exact EEG channel labels/rates/units and EDF payload length, and produces
provisional participant/object/condition matches. It never modifies raw files.
The audit inspects headers, not EEG signal quality or clock synchronisation.
Names are matched only after removing spaces/punctuation and ignoring case;
unrelated aliases are not guessed. Investigator-confirmed exceptions are loaded
from the ignored `data/audit_corrections_private.json` (or `--corrections`).
The alias is bound to the questionnaire hash; an object-label correction is
bound to the original EEG filename, hash and original label. Applied decisions
are written to a private corrections audit; source files remain unchanged.
Filename spelling variants require review.

The current inventory is `data/derived/eeg_audit_v4/`, with one EEG candidate for
each of the 352 questionnaire trials after two investigator-confirmed corrections.
There are no unmatched or multiple-candidate trials or timestamp-order conflicts.
Four filename variants and recording-quality findings remain for review.
Earlier audit outputs are superseded snapshots/development diagnostics, not
the current matching results. All eight tests pass. Review
the private findings and resolve identity/object-label ambiguities before
treating matches as final. Exit code 1 indicates review findings, not permission
to discard recordings. New audit runs require a fresh output directory.

## Raw signal-quality screening

```bash
python -m pip install -r requirements.txt
python main.py plan-timing
python main.py screen-eeg
```

The current environment already has these packages. Timing uses the corrected
`data/derived/eeg_audit_v4/` manifest (override with `--audit`). Investigator
confirms markers indicate actual touch: use touch-to-stop markers, not fixed
4–14 s. Reference is up to the final 4 seconds immediately before touch,
clipped to recording start. Half-open sample boundaries use ceil(seconds × 128).
Actual touch durations vary. Unique, ordered, finite, in-range events and
initial duration requirements are validated; missing markers are never guessed.

`plan-timing` writes `data/derived/eeg_timing_v3/trial_timing_private.csv` plus
fallback/unresolved rows and provenance. Complete valid pairs use actual markers.
Investigator confirms reference [0,4) s / touch [4,14) s for no-marker trials;
16 empty-marker files therefore use an explicitly labelled nominal fallback.
One file has a touch and TWO stops. Investigator confirms using events 1 and 2;
the later stop is ignored only for that exact source, guarded by its checksum
and private corrections record. Original CSV is unchanged. All 352 trials now
have timing: 336 actual-marker pairs (including the confirmed selection) and
16 nominal fallbacks. Other duplicate/malformed complete pairs never silently
fall back. Exit 1 means unresolved timing review is pending,
not that output generation failed. No trials are automatically excluded.

`screen-eeg` uses that timing CSV (override with `--timing`), verifies raw and
marker checksums, and measures the planned reference/touch periods in microvolts.
Ignored `data/derived/eeg_quality_markers_v3/` contains channel/trial metrics
with timing-source labels, 16 selected raw-trace plots, a review report,
pending review template, unresolved-timing table, and software/input hashes.

All 352 resolved trials (336 actual-marker + 16 nominal-fallback) loaded with
0 non-finite samples, 0 exact constant runs of at
least 1 second, and 0 import errors/warnings in the analysis windows. This does
not establish usable EEG: some inspected traces contain large abrupt shifts.
The 1-second constant-run flag is preliminary screening only. No amplitude
thresholds, rating-guided rules or automatic exclusions are applied. Full visual
review and a raw/filtered pilot are still required. Timing is manually marked,
not hardware-verified precise contact; fallback timings are investigator-confirmed
protocol boundaries, not measured events. Older quality/timing directories are
historical. See `data/derived/eeg_quality_markers_v3/QUALITY_REVIEW.md` for the
current screen. Future analyses should retain timing source for sensitivity checks.

The screen refuses to overwrite a non-empty output directory. Use a new
`--output data/derived/eeg_quality_markers_v4` for another run. Both timing and
screening outputs must be fresh; do not rerun the example over existing results.
Eighteen focused tests pass, including synthetic EDF calibration/channel order,
variable sample counts, confirmed fallback, marker precedence and source-specific event selection.

## Initial preprocessing pilot

```bash
python main.py pilot-preprocessing
```

The existing environment includes SciPy, now also pinned in `requirements.txt`.
The command uses the current audit, timing and quality outputs (override with
`--audit`, `--timing`, `--quality`) and refuses to overwrite a non-empty output.
Use `--output data/derived/preprocessing_pilot_v2` for a later run.

The initial pilot completed 19 outcome-blind cases, including long recordings,
large raw-signal excursions, both conditions, nominal fallback and the confirmed
event-selection case. It applies the report's Butterworth 1–45 Hz design N=4,
SOS forward–backward filtering with 384-sample odd padding at 128 Hz to complete
recordings before slicing analysis intervals. Output is private under
`data/derived/preprocessing_pilot/`: 19 raw/filtered comparisons, NPZ signals,
532 channel-period comparisons, filter/step diagnostics, context-sensitivity
metrics, a review report and provenance.

The combined forward–backward amplitude response is approximately −6 dB at
the design cutoffs. The full-record versus stop+3 s context comparison gave
a maximum difference of about 0.09 µV within tested analysis intervals. This
does not establish a final context rule or eliminate cross-onset artifact
contamination. Some inspected traces retain large transients after filtering.
Twenty-one tests pass. No artifacts/trials were automatically removed; full
visual annotation, retention decisions and final protocol freeze remain pending.
See private `PILOT_REVIEW.md` and `PILOT_OBSERVATIONS.md` in the pilot output.

## Pilot interval annotation and retention checks

```bash
python main.py prepare-review
```

The current local page is `data/derived/pilot_review/REVIEW.html`, with all
19 pilot cases initially pending. Open it in a browser, inspect all raw/filtered
channels, and record artifact start/end times in seconds from recording start,
affected EEG channels and a reason. `*` selects all 14 channels. Include visible
filter transients; the underlying physical cause need not be guessed.

Choose an explicit review status, enter the reviewer, and record the review.
Then **Export review JSON** and save it as
`data/derived/pilot_review/review_annotations.json`. Browser edits are in memory
until exported; a download may go to Downloads unless you choose its location.
Use the file-import control to resume an exported draft. No external service,
subjective rating display or automatic source-file modification is involved.

```bash
python main.py assess-retention
```

The assessor verifies annotation schema, input hashes, source bounds, reviewer,
timestamp and intervals. It subtracts the union of affected times across all
required channels, clips to reference/touch boundaries and counts only continuous
usable intervals ≥2 s. At least 3 s reference and 6 s touch are required under
the initial rules. Separate short fragments are never concatenated. Pending
reviews are not interpreted as clean; eligibility is not final protocol approval.
The output records candidate usable sample intervals, not deleted data.

The blank-template preview in `data/derived/pilot_retention_preview/` correctly
reports 19 pending, 0 eligible and 0 failing. No real artifact decisions have
been entered yet. All 26 tests pass; browser checks confirmed plot loading,
trial switching and the reviewer-name guard. Output directories must be fresh;
use `--output` for another run. Artifact decisions still need actual visual review.

## Automated pilot amplitude screening (flags only)

```bash
python main.py screen-pilot-artifacts
```

This reads the existing 19 pilot-filtered signals and checks 2 s windows with
1 s hops, including an end-aligned trailing window. Reference/touch are measured
separately. It compares exploratory 100/150/200 µV peak-to-peak thresholds and
0/0.5 s padding, with no threshold selected and no automatic exclusions. These
are sensitivity scenarios, not validated acquisition-specific standards.

The output report is
[SCREENING_REPORT.md](data/derived/pilot_amplitude_screen/SCREENING_REPORT.md),
with channel/window measurements, input hashes and conditional remaining-duration
calculations. An unflagged window is not certified clean; filtering can conceal
slow disturbances, and repetitive/low-amplitude artifacts can be missed.
Amplitude flags do not resolve the separate visual drafts or complete the review
page. Do not interpret duration-only scenario counts as accepted/rejected trials.

Inputs are validated against the timing manifest, channel order, sampling and
saved sample bounds. Output directories must be empty; use `--output` for a new
run. No original files, draft annotations, or review outcomes are modified.

## Full-dataset provisional preparation

```bash
python main.py prepare-eeg-provisional
```

This processes the 352 matched, timing-resolved recordings using the same
full-record filter as the pilot, saving filtered NPZ copies separately under
`data/derived/provisional_preprocessing_v1/signals/`. Each contains all 14 EEG
channels in microvolts, sample rate, source/marker hashes and analysis bounds.
No EEG samples are deleted, concatenated, interpolated or declared artifact-free.

The run also produces the same six exploratory amplitude-screen scenarios,
window/channel measurements, a processing manifest with output checksums, and
[PREPARATION_REPORT.md](data/derived/provisional_preprocessing_v1/PREPARATION_REPORT.md).
All outputs remain provisional and not reviewed. No threshold or final retention
decision is selected; this is not an analysis-ready cleaned dataset.

The current run completed 352/352 cases, with no processing errors/import warnings.
All 352 source EEG checksums and marker checksums were rechecked unchanged, all
saved filtered arrays were finite, and all 19 overlapping pilot results were
exactly identical. All 35 tests passed. Use a fresh `--output` for another run;
existing results are not overwritten. No statistics or ML has been run.

## Automated artifact handling with an uncertainty group

Historical diagnostic workflow: the user subsequently chose the all-data policy
above. Do not use its 66-trial selected subset as the default analysis population.

```bash
python main.py handle-artifacts-auto
```

This applies the versioned, project-specific `automated_consensus_v1` policy to
the separate provisional outputs. All six amplitude/padding scenarios must meet
the proposed duration requirements to select a trial. Failure under every
scenario is recorded as insufficient under the automated rules; disagreements
remain uncertain. All 19 open pilot concern cases and raw-quality findings
override the result to uncertain. These are operational rules, not a validated
artifact classifier or human-review result.

Selected trials export sample intervals under the conservative 100 µV +0.5 s
scenario. Original/filtered signals are not modified or deleted. Intervals are
never concatenated across gaps. Questionnaire-only observations are not removed
by EEG selection. Decisions are reversible manifests, with reasons and hashes;
changing the policy requires a fresh output/version, not overwriting a run.

Current result: **66 meet automated rules, 117 insufficient under those rules,
169 uncertain**. The 66 selected trials cover 19 participants, with 51 blindfolded
and 15 eyes-open trials; only 8 participants have any selected trials in both
conditions. This is substantial, unequal attrition, not a balanced final analysis
sample. No statistical/ML conclusions should be inferred from these counts.

See [AUTOMATED_HANDLING_REPORT.md](data/derived/automated_artifact_handling_v1/AUTOMATED_HANDLING_REPORT.md)
for the policy, decisions, selected intervals and participant attrition. All 40
tests pass. Existing pilot human-review statuses remain pending. The report's
methodology must be updated to describe this automated workflow if it is used;
the Word report has not been changed. Feature extraction and ML are not yet run.

## Development

Commit source code, documentation, configuration templates, and tests. Keep
local environments, raw data, processed data, and generated results out of
version control.
