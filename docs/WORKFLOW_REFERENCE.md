# Detailed workflow reference

Run commands below from the project root, not this documentation folder.
This document retains the detailed implementation history and command notes
previously in the root README. Older sections and test counts describe their
original development stage, not the latest project state. Start with the
[project overview](../README.md), [quick start](QUICKSTART.md),
[code map](PROJECT_MAP.md) and [current progress](../PROGRESS.md).

Python implementations have since moved into the `tactisense` package. Historical
flat file trees below describe earlier development stages. Root CLI and
Streamlit launch commands remain supported; use the current code map for imports.

An EEG processing and analysis project for the final-year project (FYP).

## Offline prediction prototype

TactiSense now provides an English-language Streamlit application: import an
EDF and event CSV (or explicitly confirm timing), view real EEG waveforms and
six continuous predictions, compare saved held-out examples with questionnaire
ratings, inspect historical benchmark errors, and export a result JSON.

```powershell
& '.venv/Scripts/python.exe' main.py serve-prototype
```

Open <http://127.0.0.1:8501/>. See [prototype instructions](../prototype/README.md)
for input requirements, private model preparation and restart steps. The current
local model bundle is not committed to Git. A source-only checkout requires the
private frozen dataset, original recordings and existing evaluation outputs.

The current app uses SVR for Fear, Stress, Relaxation and Pleasantness, and Random
Forest for Liking and Comfort. Families were selected after inspecting the existing
comparison, so their combined historical results are descriptive, not an independent
evaluation of the selection rule. Assigned families are internally tuned with
participant groups and refitted on all 352 trials. Exact known-file/time matches
replay the corresponding saved held-out predictions, not full-data training fits.
Unmatched files are not automatically independent participants. Each card and
export identifies the model; the performance page retains all three models and
both benchmarks. The original Ridge bundle is preserved as a legacy comparison.
This is **offline research software**, not a real-time device application,
validated artifact repair, reliable emotion detector or public production service.
Original model arrays and analyses remain unchanged; the new selected bundle is
stored separately. All 157 tests pass, including numeric SVR/forest export,
Streamlit interaction, per-target disclosure and launcher tests. The older HTTP
interface is retained only as an English-language legacy implementation.

## Exploratory feature/model comparison

```powershell
& '.venv/Scripts/python.exe' main.py explore-eeg-ml --workers 4
```

This separate supplement compares original EEG differences, relative-power
differences and log absolute-power changes with PLS/Elastic Net. It retains all
352 trials and uses participant-held-out evaluation with training-only feature,
family and hyperparameter selection. It does not replace the app, mutate the
active analysis pointer or overwrite prior results. Choose a fresh `--output`
for another run; an existing directory is protected.

The completed exploratory pipeline did not consistently improve on the current
app's historical family scores. See the local/private
[exploration report](../data/derived/ml_feature_exploration_v1/EXPLORATION_REPORT.md).
This reuses previously inspected data, not a new independent validation dataset.

## Project language

Use English for source code, user interfaces, runtime messages, tests and project
documentation. Chat explanations to the user may be Chinese. Preserve original
participant documents, source filenames and frozen historical research outputs
in their original language; do not translate or alter research evidence.

## Current analysis population: all collected trials

The user explicitly chose to retain **all 352 formal trials from 22 participants**:
176 blindfolded and 176 eyes-open. The earlier 66-trial automated subset is now
a historical diagnostic, **not the default analysis set**.

```bash
python main.py prepare-all-data
```

The current manifest is
[all_trials_private.csv](../data/derived/all_data_analysis_v1/all_trials_private.csv),
with complete marker/confirmed-nominal reference and touch intervals, and
[ALL_DATA_REPORT.md](../data/derived/all_data_analysis_v1/ALL_DATA_REPORT.md).
[ACTIVE_ANALYSIS.json](../data/derived/ACTIVE_ANALYSIS.json) records this selection
and its hashes. Spectral feature extraction has completed for all 352 trials.
Quality flags are warning metadata only: no trial or time section
is excluded under this version. Duplicate exports and long post-stop context
are not extra formal trials.

This is **filter-only preprocessing, not artifact-free certification or artifact
repair**. Flagged and uncertain recordings remain included without being labelled
clean. Contamination can affect EEG features and conclusions; balanced counts
alone do not establish valid inference. Report the limitations and preprocessing
sensitivity. Descriptive summaries, RQ1 questionnaire object tests and subjective
condition/gender comparisons are complete. EEG factorial models have been
numerically processed, but residual warnings limit inference. EEG-rating models
are now numerically processed too; nested ML evaluation is complete. A separate factorial
CRV3 sensitivity check is complete; some EEG findings depend on the method.
All 157 tests pass (including the per-target Streamlit prototype and exploration).

## Results and Discussion working draft

A separate local/private [Word draft](../Report/RESULTS_AND_DISCUSSION_DRAFT_v1.docx)
now covers all five research questions, eight result tables and two figures.
The original FYP I report is unchanged. Source hashes, exact table-cell values
and document-package structure were checked. This is not a submission-ready
report: Word pagination/style review, scientific-literature comparison and
integration of actual-protocol corrections into the original report remain.
The draft and its private provenance are ignored by Git.

## Nested EEG rating prediction

```bash
python main.py evaluate-eeg-ml
```

Implements report Section 3.12 with all 140 EEG deltas and six original targets.
Each of the 22 participants is held out in turn, including all their 16 trials.
Each outer training set uses five-fold shuffled participant GroupKFold (seed 42)
to select Ridge (6 candidates), RBF-SVR (36) and Random Forest (8). Candidate
selection averages participant MAEs across all inner OOF predictions, not fold
scores or trial-weighted errors. Exact ties keep the first report-listed candidate.

Ridge/SVR scalers are fitted on each training subset only; RF uses unscaled
features, 200 trees, seed 42. Original targets are not centred or scaled. Mean
and median dummies use only outer training ratings. No object/participant IDs,
metadata, other ratings, quality flags, held-out means or full-data significance
selection enter predictors. Continuous predictions are neither rounded nor clipped.

The fixed plan and split manifest are saved before outcomes. Each completed
target/participant fold saves predictions, candidate scores, selected parameters,
warnings/failures and training-only scaler audit hashes. Incomplete model coverage
is not silently averaged into a full-coverage headline metric. The full run uses
four isolated processes and completed all 33,660 fits without invalid candidates
or failed outer fits. All private outputs are under
[ml_all_data_v1/](../data/derived/ml_all_data_v1/).

See the local/private [ML report](../data/derived/ml_all_data_v1/ML_REPORT.md),
[error chart](../data/derived/ml_all_data_v1/prediction_errors.png) and
[validation record](../data/derived/ml_all_data_v1/VALIDATION.md). All 132 folds,
33,660 fit logs, metrics, paired comparisons and hashes pass saved-output checks;
one fold was separately refitted for all five models. Mean-MAE gains over the
better constant benchmark are small (under 0.05 rating points where positive).
Relaxation and pleasantness do not beat both benchmarks. This is limited
additional predictive value, not a reliable emotion detector or significant
improvement claim. No final deployment model was trained.

MAE/RMSE mean and SD use equally weighted participants. EEG-model R2/Spearman
use median/IQR of defined values with valid counts; undefined values stay N/A.
Benchmark comparisons are paired and descriptive, not significance tests. This
evaluates new people doing the same objects, not new objects or proven
emotion-specific neural decoding. Filtering does not certify artifact-free inputs.

## EEG-rating associations: numerical run complete, interpretation limited

```bash
python main.py test-eeg-rating-associations
```

Follows report Section 3.11.4: 840 additive random-intercept REML models,
one EEG response and one rating dimension per model. Within-person ratings
subtract each person's mean across all 16 trials; the mean rating, categorical
object, condition and gender are adjustment terms. Original ratings remain
unchanged, and this centering is not an ML input construction procedure.

All 352 trials remain included in every attempt: 651 numerically estimable
models, 189 N/A (111 invalid fixed covariance, 78 nonconvergence). All accepted
models have residual warning flags. Conditional counts are BH 3/840 and BY
1/840 under the same full family, with N/A retained as 1 only for adjustment.
This is not validated physiological evidence. The factorial CRV3 check does
not validate these association models; no association CRV3 check or ML has run.

See the local/private [association report](../data/derived/eeg_rating_associations_all_data_v1/ASSOCIATION_REPORT.md)
and [saved-output verification](../data/derived/eeg_rating_associations_all_data_v1/VALIDATION_AND_REVIEW.md).
Independent checks cover all accepted GLS coefficients, reconstructed observed
Hessian covariance, CIs, tests and full-family corrections. One representative
residual composite was reviewed; this is not full visual or artifact validation.

## Spectral features: completed for all 352 trials

```bash
python main.py extract-eeg-features
```

Uses the active all-data pointer, verifies input hashes, and refuses to overwrite
a nonempty output directory. For a repeat run, provide a fresh `--output` path.
The [feature report](../data/derived/eeg_features_all_data_v1/FEATURE_REPORT.md)
documents 140 reference, 140 touch and 140 touch-minus-reference features per
trial. Only the 140 difference columns are planned primary EEG predictors;
IDs, conditions, object codes and quality flags are separate metadata.
Features and questionnaire ratings are now matched in a separate computationally
verified snapshot; this is not final scientific approval or artifact validation.

Welch settings: 128 Hz, 2 s periodic Hann, 50% overlap, nfft 256, constant
detrending, one-sided mean density. Band power uses trapezoidal integration
over delta 1-4, theta 4-8, alpha 8-13, beta 13-30 and gamma 30-45 Hz;
relative power uses integrated 1-45 Hz as denominator. Absolute power is in
microvolts squared. Disjoint intervals are never concatenated; their PSDs are
weighted by Welch window counts. See the
[SciPy Welch reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html).
Tests cover known sine power, mixtures, units/scaling, DC offsets, shared band
endpoints, gap handling, window counts and failure without silent imputation.

## Verified feature/rating snapshot

```bash
python main.py prepare-analysis-dataset
```

Compares all 2,112 saved ratings directly against source Word XML cells and
context, checks the frozen participant mapping and all 352 original EEG hashes,
and strictly joins all 352 trials by participant, condition, trial position and
object. It refuses missing/duplicate keys, altered sources, mismatched ratings,
invalid targets, extra predictor columns and nonempty output directories.
This is automated source verification, not human visual review or proof of
physical contact timing/participant identity.

The private [dataset report](../data/derived/analysis_dataset_all_data_v1/DATASET_REPORT.md)
links separate predictor (140 columns), target (six ratings), metadata and
subjective-only tables, plus source-cell checks and a frozen participant map.
Join on `trial_id`; IDs, gender, condition, objects, quality flags and other
ratings are not primary EEG predictors. Future train/test splits must group
by participant, not trial rows. Snapshot inputs, schema and outputs have saved
checksums. All 352 trials remain included, with no missing target values.
No statistics, normalization, model fitting or artifact repair is performed.

## Descriptive summaries

```bash
python main.py describe-dataset
```

The private [descriptive report](../data/derived/descriptives_all_data_v1/DESCRIPTIVE_REPORT.md)
links seven charts: ratings by object, gender and score distribution; absolute
and relative EEG before/during touch; channel/band changes; and quality/timing.
CSV tables preserve all 14-channel detail and provide mean, median, Q1/Q3, IQR,
sample SD, min/max and trial/participant counts. All 352 trials remain included.

Object-specific summaries use one trial per person. Across-object summaries
first average the eight objects within each participant, then summarise across
22 participants (or 11 per gender). Trial response counts are labelled as
repeated measures, not independent subjects. Quantiles use linear interpolation;
IQR shows spread, not confidence intervals. EEG overview charts average
channel-wise powers, not EEG waveforms. Absolute-power charts use a log scale.
Patterns are descriptive only and may reflect unresolved artifacts; no p-values,
significance claims, artifact repair or ML results are produced.

## RQ1 questionnaire object comparisons

```bash
python main.py test-questionnaire-objects
```

Follows the existing report's Sections 3.11.2/3.11.7: 12 tie-corrected Friedman
tests and all 336 planned paired object comparisons, with BH correction in
separate full-size families. Signed ranks omit zero differences, preserve tied
absolute ranks, enumerate up to 100,000 sign assignments or otherwise draw
100,000 resamples from deterministic seed-42-derived streams. Monte Carlo tails
use the plus-one correction. All-zero pairs get p=1 and undefined rank-biserial;
non-estimable tests stay N/A, with 1 only at the correction position.

The private [RQ1 report](../data/derived/rq1_questionnaire_objects_v1/RQ1_REPORT.md)
contains all 12 omnibus and 336 paired results, raw/BH p-values, Kendall W and
signed rank-biserial effects. All 352 questionnaire trials remain included;
EEG quality flags never gate these subjective analyses. Results are 12/12
omnibus and 201/336 paired comparisons below BH p=0.05 within their respective
families. This does not mean every object differs or establish EEG prediction.
Wilcoxon requires symmetric paired differences under its null; Monte Carlo
p-values have sampling uncertainty. Settings were saved before the run, not
preregistered, and no causal or study-wide FDR guarantee is claimed.
See [SciPy's signed-rank documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html)
and [permutation conventions](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html).

## Questionnaire condition and exploratory gender comparisons

```bash
python main.py test-questionnaire-condition-gender
```

The private [condition/gender report](../data/derived/questionnaire_condition_gender_v1/CONDITION_GENDER_REPORT.md)
contains all 48 same-person/same-object condition comparisons and 96 exploratory
female/male comparisons. Separate BH families retain every planned position.
Condition tests reuse the verified tie/zero-aware signed-rank permutation code.
Gender tests use female Mann-Whitney U, average ranks and participant-label
permutations with fixed group sizes (11 female, 11 male), not paired participants.
At most 100,000 assignments are exact; otherwise 100,000 seeded assignments use
inclusive two-sided tails with the plus-one correction. Plans, directions,
effect sizes, group sizes, tail counts and source checksums are saved.

Nine of 48 condition comparisons and zero of 96 gender comparisons pass BH
p < 0.05 within their separate families. Zero significant gender tests is not
proof of equivalence or absence of differences. Condition differences do not
isolate a visual cause because blindfolding, eye state and block order change
together. Gender analyses are observational/exploratory, with small groups;
Mann-Whitney concerns distributions/ordering, not generally medians alone.
All 352 questionnaire trials remain included without EEG quality gating.
No EEG inferential model or ML model has run.

## EEG factorial models: numerical run complete, interpretation limited

```bash
python main.py fit-eeg-factorial
```

The active numerical run is
[v2](../data/derived/eeg_factorial_all_data_v2/EEG_MIXED_MODEL_REPORT.md), not v1.
All 140 original-scale EEG difference responses use the report's sum-coded
object x condition x gender fixed effects, participant random intercept and
REML, with L-BFGS then BFGS for numerical failures. All 352 trials stay included.
There are 108 numerically estimable models and 32 N/A models, not excluded trials.

The initial v1 outputs were invalidated by independent checks: 16 apparently
converged boundary fits had incorrect fixed coefficients. A regression-tested
GLS-equation guard now rejects them before the fixed optimizer fallback.
All accepted v2 coefficients, SEs and Wald tests match independent block-inverse
GLS calculations. Failures remain visible at their original family positions.

Seven joint terms per feature give 980 planned tests in full 140/280/560
object/condition-related/gender-related families. BH outputs are 3/42/0;
BY sensitivity outputs are 2/33/0. **These are conditional model outputs, not
validated EEG findings:** all 108 accepted fits have residual flags, including
uneven participant variance; many also have heavy tails or extreme residuals.
See [validation and initial review](../data/derived/eeg_factorial_all_data_v2/VALIDATION_AND_REVIEW.md).
All 108 diagnostic composites are saved, with four individually inspected;
further review/sensitivity work is pending. No data removal, response
transformation, artifact repair, EEG-rating association or ML is hidden in
this command. The 32 coefficient positions per model have pointwise 95% CIs;
these are not multiplicity-adjusted intervals or small-sample corrections.

## All-data EEG sensitivity check (secondary, not a replacement)

```bash
python main.py check-eeg-sensitivity
```

The investigator agreed to the separately documented OLS factorial mean model
with participant-cluster CRV3 covariance, small-sample correction, t(21)
pointwise CIs and joint F references with 21 denominator df. Same 352 trials,
140 responses, 32-column sum design, seven terms and full 140/280/560 BH/BY
families. No response transform, cleaning, quality exclusion or feature selection.

The [sensitivity report](../data/derived/eeg_sensitivity_all_data_v1/SENSITIVITY_REPORT.md)
preserves original-versus-secondary comparisons for every term. All 140
secondary fits and 980 term tests are estimable, without erasing the primary
32 N/A models. All 108 comparable primary point estimates agree to numerical
precision. Every covariance passes an independent block-leverage check, and
saved outputs were also checked against direct participant-deletion cell means.

Secondary BH counts are 0 / 25 / 6 versus original 3 / 42 / 0; BY counts are
0 / 9 / 0 versus 2 / 33 / 0. Of the original 42 condition-related BH findings,
22 are retained and 20 are not; three additional shared-estimable tests pass only
the secondary BH analysis. One of the six secondary gender BH findings has a
primary N/A fit. These are method-dependent results, not proof of absence or
confirmation of gender/brain effects. Only 22 independent clusters are available;
robust uncertainty does not repair artifacts or protect mean estimates from
extreme contamination. Primary data, outputs and model failures stay unchanged.

## Historical repository status (superseded)

Questionnaire extraction, read-only EEG inventory/matching and preliminary
raw-signal screening, full-dataset provisional filtering and alternative
selection manifests and spectral features are implemented through `main.py`.
The active all-data policy is described above; validated artifact-free cleaning,
statistics and modelling are not yet implemented. See
[the aggregate progress summary](../PROGRESS.md) for progress. The detailed
implementation tracker stays local because it includes participant-level notes.

## Historical project layout (superseded)

The tree below records the initial layout only; do not recreate these empty
root placeholders or the old flat Python modules. The current organization is
documented in the [project map](PROJECT_MAP.md): Python lives in `tactisense/`,
page assets in `prototype/`, and operation helpers in `scripts/`.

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
cell audit preserves the original text; the confirmation itself is private.
The corrected extraction is in
`data/derived/questionnaires_v2/`; the earlier output is retained for comparison.
All 2,112 cells now parse with zero extraction issues. A subsequent dataset
snapshot verifies every source XML cell and matches all 352 trials to EEG;
human visual verification remains unclaimed. Trial order follows
document sequence within each condition, independently of object identity.
Initial participant IDs were assigned by sorted relative document path. The
dataset snapshot copies and hashes that mapping rather than reassigning IDs;
do not regenerate IDs after adding or renaming source files.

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
[SCREENING_REPORT.md](../data/derived/pilot_amplitude_screen/SCREENING_REPORT.md),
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
[PREPARATION_REPORT.md](../data/derived/provisional_preprocessing_v1/PREPARATION_REPORT.md).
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

See [AUTOMATED_HANDLING_REPORT.md](../data/derived/automated_artifact_handling_v1/AUTOMATED_HANDLING_REPORT.md)
for the policy, decisions, selected intervals and participant attrition. All 40
tests pass. Existing pilot human-review statuses remain pending. The report's
methodology must be updated to describe this automated workflow if it is used;
the Word report has not been changed. Feature extraction and ML are not yet run.

## Development

Commit source code, documentation, configuration templates, and tests. Keep
local environments, raw data, processed data, and generated results out of
version control.
