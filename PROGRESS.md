# Implementation progress

Updated: 2026-12-02. Aggregate project status only; participant-level research
records, source documents and the detailed implementation tracker remain local.

## Completed

- Completed the separately authorised exploratory PLS/Elastic Net experiment:
  three fixed feature variants, all 352 trials/22 people, 132 outer evaluations,
  23,760 inner fits and 792 outer fitted models; zero failures/exclusions.
  Family/feature/parameters chosen on inner participant-balanced OOF errors.
  All 157 tests pass. Independent checks refit all 792 outer models exactly,
  reconstruct one full 180-fit inner search, and check 19,008 predictions and
  1,188 participant metric rows. No consistent improvement over current-app
  historical family scores; live prototype and previous outputs remain unchanged.
  All 352 EDF hashes match; 22 DOCX present, 21 current hashes match and one is
  temporarily unreadable for a new checksum. Frozen rating inputs match hashes.

- Implemented the user-confirmed per-target prototype policy: SVR for Fear,
  Stress, Relaxation and Pleasantness; Random Forest for Liking and Comfort.
  Separately saved numeric v2 bundle, original parameter grids tuned with
  participant groups, all 352 trials used. All 146 tests pass; eight integration
  checks verify replay/inference and unchanged data. Existing Ridge weights,
  original ML comparisons, 352 EDFs and 22 questionnaires are preserved.
  This policy was selected after viewing the existing comparison; historical
  selected-model scores are descriptive, not a newly validated selection rule.
  UI cards, exports and the all-model benchmark table disclose model identities
  and selection limits. No calibrated single-prediction confidence is provided.

- Migrated TactiSense to Streamlit 1.67.0 with an English-only interface, runtime
  messages and usage documentation. Default localhost port is 8501; CORS/XSRF
  protection stays enabled and usage telemetry is disabled. All 136 tests pass,
  including 12 Streamlit AppTest, payload and launcher checks; pip check passes.
  Actual browser held-out replay, actual-rating comparison, synthetic EDF/CSV
  import, performance page and session-history restore checks pass. No retraining
  or modifications to model arrays, original recordings or previous research results.
- Built TactiSense, a functional offline prediction prototype with a colourful
  English interface, EDF/event import, explicitly confirmed manual timing,
  actual 14-channel waveforms, six continuous predictions, saved held-out
  examples and questionnaire comparison, historical benchmark display,
  session-only history and JSON export. See [usage](prototype/README.md).
- Prepared a numeric-only six-target fixed Ridge demo bundle using all 352
  trials/22 people with grouped internal tuning. Existing LOSO evaluation is
  unchanged; known-file/time matches replay saved held-out predictions, while
  modified training files and unmatched files have explicit scope warnings.
  Local-only processing; no raw files modified and no model/data cloud upload.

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
- Checked all 2,112 ratings directly against the original Word XML cells and
  source context, with no mismatches; verified all 352 original EEG hashes.
- Matched all 352 trials one-to-one into separate 140-predictor, six-target,
  metadata and subjective-only tables, with no missing ratings or exclusions.
- Saved a versioned computational snapshot with participant mapping, schema
  and input/output checksums. No participant IDs were reassigned.
- Generated seven descriptive charts for questionnaire responses, EEG band power
  and channel changes, and quality/timing; all 352 trials remain included.
- Exported rating/EEG summary tables with participant-level aggregation across
  objects, plus repeated-trial rating counts and quality/duration summaries.
  These show patterns, not significant differences or predictive accuracy.
- Completed RQ1 questionnaire object comparisons following the existing written
  plan: 12 Friedman tests and all 336 paired comparisons, with separate full-family
  BH adjustments, effect directions and tie/zero-aware sign permutations.
  All 12 omnibus and 201 paired comparisons have adjusted p < 0.05; this is
  object-associated questionnaire evidence, not EEG prediction or a causal claim.
- Completed all 48 paired questionnaire condition comparisons and 96 exploratory
  female/male comparisons under separate full-family BH adjustments. Nine
  condition comparisons and zero gender comparisons pass adjusted p < 0.05.
  The latter is not evidence of equivalence. All 352 trials remain included;
  condition pairing uses participant/object identity, not presentation order.
- Numerically processed all 140 EEG factorial random-intercept models with
  sum coding and REML: 108 estimable, 32 N/A, with all 352 trials retained.
  Full 980-term BH/BY families, coefficient CIs, attempts and diagnostics saved.
- Invalidated the initial boundary-fit run after independent equation checking;
  the corrected v2 coefficients/SEs/Wald tests pass independent GLS checks.
  All accepted fits still have residual diagnostic flags. Conditional p-value
  outputs are not validated EEG findings; detailed review/sensitivity remains open.
- Completed the investigator-agreed all-data secondary CRV3 check: all 140 OLS
  factorial fits and 980 term tests estimable, original REML outputs preserved.
  Original comparable point estimates agree, but corrected results differ:
  secondary BH 0/25/6 and BY 0/9/0 across the 140/280/560 families. Twenty-two
  of 42 original condition-related BH findings remain, none of three original
  object-related BH findings remain. This is sensitivity evidence, not artifact
  correction, validated physiological inference, absence or equivalence.
- Numerically processed the planned 840 EEG-rating random-intercept models,
  separating within-person ratings from participant mean ratings and adjusting
  for object, condition and gender. All 352 trials retained in every attempt:
  651 estimable, 189 N/A; all accepted fits have residual warning flags.
  Conditional full-family counts are BH 3/840 and BY 1/840, not validated EEG
  findings. Independent saved-output checks validate all accepted coefficients,
  reconstructed Hessian covariance, CIs, tests, corrections and unchanged inputs.
- Implemented nested EEG regression with the fixed report grids, shuffled
  participant-group tuning, fold-local scaling, all 140 EEG-only predictors,
  six original targets and both training-only constant benchmarks. Synthetic
  LOSO and held-out-target perturbation tests pass. Completed all 132 outer
  target/participant evaluations and 33,660 fits, with zero failed outer models,
  invalid candidates or exclusions. All predictions/metrics, full fit audits,
  paired comparisons and recorded hashes pass saved-output checks; one fold
  was separately refitted for every model. Mean-MAE gains versus the better
  constant benchmark are under 0.05 rating points where positive; two ratings
  do not beat both benchmarks. Results support limited additional predictive
  value, not reliable emotion decoding. A six-panel result chart was inspected.
- Created a separate local/private Word Results and Discussion draft covering
  all five research questions, with eight source-checked tables, two embedded
  figures, methodological limits and a final-integration checklist. Original
  FYP I report and all research outputs are unchanged. Package/XML, table-cell
  and source-hash checks pass; Word layout review and literature integration
  remain pending. The draft is not submission-ready.

## Current limitations

- Filtering is not validated artifact repair or artifact-free certification.
- 303 trials trigger an amplitude warning in at least one exploratory screening
  setting. This is not a count of proven unusable trials; all remain included.
- Some pilot reference periods show unresolved disturbances, which may affect
  reference-subtracted features. Quality flags are not affective labels.
- Sixteen trials use protocol-based timing rather than recorded contact markers.
- Source XML verification is automated, not human visual verification or
  independent confirmation of participant identity or physical contact timing.
- The computational snapshot is not final scientific approval; signal-quality
  sensitivity and final analysis-plan decisions remain open.
- Complete and balanced trial counts do not guarantee unbiased inference.

## Next steps

1. Use the saved snapshot without reassigning participant IDs or dropping trials.
2. Resolve/document remaining analysis-plan and quality-sensitivity limitations.
3. Report the EEG diagnostic concerns and method dependence, preserving both
   primary and secondary results rather than choosing by p-value. Further
   detailed review remains open. EEG-rating associations are numerically
   processed but assumption-limited; their own robust sensitivity has not run.
4. Review the separate Results/Discussion Word draft, integrate verified
   literature and correct the original report's planned versus actual
   sample/protocol details. Check required formatting and chapter numbering;
   retain the limitations and do not revise grids from held-out outcomes.
5. Final reproducibility/package review and report submission remain pending;
   the offline demo model is prepared, but no production model, real-time device
   integration or external/unfamiliar-object validation is complete.

## Amplitude-warning / error diagnostic — 2026-12-02

Completed a descriptive comparison of existing amplitude warnings and saved
participant-held-out errors for the prototype's current target-specific families.
All 352 trials remain included. Examined all three existing thresholds without
selecting a cleaning threshold. Warning prevalence was higher for eyes-open
recordings at each threshold; within-person error contrasts varied by target and
threshold. The diagnostic does not demonstrate that artifacts caused prediction
weakness or that repair would improve performance. No signals, ratings, features,
models, active-analysis pointers or prototype behavior were changed. No new
Python code or tests; the previous 157-test result is unchanged, not rerun here.
Details: [private diagnostic](data/derived/ml_feature_exploration_v1/QUALITY_ERROR_DIAGNOSTIC.md).

## All-trial preprocessing comparison plan — 2026-12-02

Prepared a [feasibility and comparison plan](data/derived/ml_feature_exploration_v1/PREPROCESSING_COMPARISON_PLAN.md).
The next step is a label-blind acquisition/signal inventory, not automatic ICA
component removal. No cleaning candidate is yet qualified. The plan preserves
all 352 trials, requires a deployment-compatible processing contract, defines
grouped evaluation safeguards and requires a frozen failure policy before any
candidate evaluation. No data, models or prototype behavior were changed; no
new code, model fits or tests were run for this document.

## No-removal ICA initialization stability — 2026-12-02

Completed a separately specified, label-blind diagnostic on all 352 recordings:
14-component FastICA, fixed seeds 0/42/2026, three pairwise one-to-one source
comparisons per recording. The plan and source hash were saved before fitting.
Of 1,056 runs, 429 converged and 627 did not; no execution failures. Only 107
recordings had all three starts converge. Their median worst assigned correlation
across all pairs/components was 0.6751. This configuration is not qualified for
automatic artifact removal. These are not trial-rejection decisions.
No components, recordings, ratings or prediction features were removed/changed;
no new prediction model or prototype replacement. The full 169-test suite passed.
Independent validation checked 1,056 saved transforms/comparisons and 22 refits;
maximum correlation discrepancy 1.78e-15, protected inputs unchanged.
Details: [local technical report](data/derived/ica_stability_v1/STABILITY_REPORT.md).

## Project organization — 2026-12-02

Replaced the long root README with a short navigation/startup overview. Preserved
its complete previous body in [the workflow reference](docs/WORKFLOW_REFERENCE.md),
with relative links adjusted and older stage-specific notes explicitly labeled.
Added a [quick start](docs/QUICKSTART.md), [complete root-module map](docs/PROJECT_MAP.md),
[data policy](docs/DATA_POLICY.md), private derived-output index and
[Python operation helper](scripts/project.py) for run/test/check/dry-run actions.
Existing source modules were not moved into a new package: original imports,
launchers and historical source hashes remain valid for those unchanged files.

Verified all 66 snapshotted existing Python/test, active-pointer and selected-model
files were byte-identical after organization. Original EEG, questionnaire and Word
report paths were not changed; user launch notes, editor settings, existing ignore
rules, placeholder folders and exports were preserved. No study outputs were
recomputed, no packages upgraded and nothing committed or pushed.

Five new organization/helper tests passed, including out-of-directory operation,
argument validation, exit-code propagation, complete module-map coverage and
public documentation/link checks. A PowerShell-helper draft was blocked by the
local signing policy and replaced with the Python helper without changing system
security settings. CLI help and `pip check` passed. The real local prediction
engine loaded and returned six saved held-out predictions. The first full run
encountered one pre-existing HTTP WinError 10053; the 14 focused prototype tests
and final full **174-test suite** then passed without changing HTTP code.

## Streamlit browser verification — 2026-12-02

Started the existing application on localhost:8501 using the documented helper.
Verified real held-out examples, actual-rating toggle, performance navigation,
history restoration, one original EDF/event-CSV upload and manual-confirmation
guards in a separate browser session. All 13 focused Streamlit tests passed.
Real export JSON content passed validation; native browser file-save completion
remains a manual check. No app source, model, feature or study-data changes.
The server was left running. Details and remaining checks:
[functional verification](docs/STREAMLIT_ACCEPTANCE.md).

## Separate SVR-only preview — 2026-12-02

Prepared the user-requested six-SVR preview in a new private bundle and started
it on localhost:8502. The original mixed-family default remains at 8501; no
default model mapping or active-analysis pointer was replaced. Added strict
schema-3 policy/disclosure guards, manifest-driven labels/exports and an all-SVR
performance explanation while preserving schema-2 behavior. All six targets
use the original grid and participant-group tuning: 1,080 inner fits plus six
final fits. Known-file replay uses original saved SVR LOSO values, not training
fits. Historical MAE is unchanged for four targets and slightly higher for
liking/comfort compared with the original app; no improvement claim.

All 177 tests passed. Independent checks refit six final models, verified all
2,112 held-out values, and confirmed the four already-SVR arrays were identical.
Real-data Streamlit AppTest verified six cards, ratings and the performance
mapping. Twenty-five original model/evaluation/input files remained unchanged.
No raw EEG, questionnaire, Word report or historical evaluation was edited.
Details: [private preview record](data/derived/prototype_svr_preview_v1/PREVIEW_REPORT.md).

## Reproducibility and privacy

The subsequent [acquisition/signal feasibility inventory](data/derived/preprocessing_feasibility_v1/FEASIBILITY_REPORT.md)
checked all 352 EDFs, 352 acquisition sidecars and 352 saved filtered arrays.
Source/output hashes matched; full-record filtering reproduced every saved array
exactly. All analysis periods have finite samples and centered numerical rank 14;
there were no one-second exact constant runs or digital-rail contacts within
reference/touch periods. One touch period contains 22 vendor-interpolated sample
times already present in the original export. No dedicated EOG/ECG labels or
measured positions were established; all sidecars report an unknown montage.
At that inventory stage, ICA stability and artifact identification were unverified;
the subsequent no-removal initialization diagnostic is recorded above.
No correction, exclusion, ICA fit or model change was made. Five new focused
tests passed. The first full run had one pre-existing HTTP WinError 10053;
14 focused prototype tests and the final full 162-test run passed without changes.

Run `python -m unittest discover -s tests -v` after installing the pinned
requirements. There are 223 tests covering extraction, matching, timing,
filtering, interval handling, quality screening, spectral calculations,
source verification, strict feature/target joins, descriptive aggregation,
Friedman effects, exact/permutation signed ranks, independent label-permutation
Mann-Whitney tests, condition pairing, gender consistency, factorial sum coding,
REML recovery/fallback, independent GLS guards, residuals, full-family BH/BY,
CRV3 covariance, cluster/term ranks, group-based F/t, complete method comparisons,
within-person centering, additive association design, slope recovery, rating
alignment and the complete 840-test association family; nested ML participant
splits, listed candidate/tie order, failure handling, participant-balanced scores,
fold-local scaling, undefined metrics and synthetic leakage-invariance checks;
numeric model persistence, input/timing guards, original feature calculations,
held-out/training/unmatched source distinctions and local HTTP protections;
Streamlit page navigation, upload/timing gating, stale-result clearing,
actual-rating toggles, session restore/clear, exports and local-only launching;
SVR/forest numeric persistence, target ordering, float32 forest thresholds,
tree-structure guards and per-target selection disclosure in replay/UI/export;
exploratory feature formulas, joins, grouped nested selection, target-perturbation
invariance, warning/failure handling and prevention of partial-coverage summaries.

Real rating confirmations load from ignored
`data/rating_confirmations_private.json`; a checkout without private inputs has
no such confirmations and does not automatically accept annotated ratings.
Public tests use synthetic responses, not participant questionnaire responses.

The repository contains code, tests, the UI template and aggregate documentation.
Raw data, questionnaire documents, the Word report, local environments, private
corrections, detailed notes and derived research outputs are not uploaded.

## Python package organization

Implementation modules are grouped under [tactisense/](tactisense/): ingestion,
preprocessing, features, analysis, ML and application code. The root
[main.py](main.py) and [streamlit_app.py](streamlit_app.py) are stable launch
wrappers. Imports, shared resource roots, source-provenance paths, tests and
current documentation links were updated together. Personal scripts using old
flat module imports need the package paths in the [code map](docs/PROJECT_MAP.md).

Before this refactor, all 177 tests passed. After relocation, all 183 tests passed,
including package import checks, resource defaults, diagnostic module help and
CLI use from a different working directory. Streamlit interaction tests also
exercise the unchanged root launch wrapper. This validates software organization,
not EEG artifact correction or prediction accuracy.

Original data, Word files, numeric models and historical result manifests remain
in place. Historical source hashes were not rewritten, and analyses were not
rerun. The active preprocessing remains provisional 1-45 Hz filtering. See the
[preprocessing guide](tactisense/preprocessing/README.md) for its limits.

Read-only integration checks also loaded both existing app bundles, verified
their frozen inputs and produced six scores from a held-out example per bundle.
The mixed-family and SVR-only bundle identifiers remained `630d7ffdbb2d02eb` and
`016c3934b10f2210`, respectively; each loaded all 352 trials. The operation helper
passed its CLI and dependency checks. No dependencies were installed or upgraded.

## Separate notebook-inspired ICA candidate experiment

**Historical first-gate results below are superseded by the stopping-status
correction in the following section. The old counters were not valid evidence
of nonconvergence.**

The [new preprocessing implementation](tactisense/preprocessing/eeg_ica_cleaning.py)
adds a separate outcome-blind average-reference/extended-Infomax/ICLabel experiment.
Optional ICLabel 0.10.0 and ONNX Runtime 1.32.0 were installed for this later stage;
the existing pinned core dependency versions remained unchanged and `pip check`
passed. Optional versions are recorded in
[requirements-preprocessing.txt](requirements-preprocessing.txt).

The rank-based pilot and a separate notebook-style 99%-PCA-variance follow-up
used the same eight recordings, selected without ratings or model errors: the
first trial per condition for four evenly spaced sorted participant IDs. Each
recording was fitted independently with seeds 42 and 2026. The rank profile used
13 components; the variance profile used 9-13. Lower-variance PCA dimensions were
retained during no-exclusion reconstruction, not discarded as a cleaning method.

For each profile, seven recordings reached the fixed 1000-iteration limit in
both seeds. One completed both fits, but had no eye/muscle component meeting the
frozen score and source-matching criteria. No components were removed, no channels
were interpolated, no trials were excluded and neither profile was promoted to
automatic full-dataset cleaning. These engineering pilots do not prove that all
ICA methods fail or that the recordings have no artifacts.

All 205 tests passed, including 22 new synthetic preprocessing checks. Independent
checks verified both runs' output and protected-input hashes, all 16 saved trial
arrays, exact original-filter crops, unchanged timing and average-reference
calculations. No-component reconstruction roundoff was at most
`5.240252676230739e-14` microvolts. This is numerical verification, not scientific
artifact-identification validation.

The active 352-trial dataset, EEG/questionnaire analyses, application and existing
models remain unchanged. No new model evaluation was run. See the
[experiment guide](docs/ICA_PREPROCESSING_EXPERIMENT.md) and private
[rank pilot report](data/derived/ica_cleaning_pilot_v1/CLEANING_REPORT.md) /
[variance pilot report](data/derived/ica_cleaning_pilot_variance99_v1/CLEANING_REPORT.md).

## ICA stopping-status correction and v2 pilot checks

The initial `n_iter_ < max_iter` eligibility gate was incorrect for the installed
MNE 1.13.2 Infomax implementation. On a weight-change stop, the optimizer can set
its returned counter to the iteration cap. A controlled run completed three
logged updates but returned 50. This was a software interpretation error, not
established failure of seven recordings. No original study result was replaced
on the basis of that gate.

The corrected implementation observes only official Infomax return-frame stopping
scalars, with no library patch, parameter relaxation or increased iteration cap.
It restores the trace hook on exit and refuses an active debugger/coverage trace.
Unknown stopping state remains unresolved. Regression tests reproduce the
overloaded-counter case, genuine cap state, small-angle stop and hook restoration.

Both corrected eight-record profiles completed 16 seed fits: 14 met the original
weight-change threshold, two met the original small-angle criterion. The
[rank v2 pilot](data/derived/ica_cleaning_pilot_rank_v2/CLEANING_REPORT.md) produced
three experimental one-component removals; the
[99%-variance v2 pilot](data/derived/ica_cleaning_pilot_variance99_v2/CLEANING_REPORT.md)
produced four. These are counts on the same convenience pilot, not accuracy
measurements or seven unique cleaned study trials. No component eligibility or
signal-energy threshold was relaxed.

Independent checks verified exact equality of v1/v2 unmixing, PCA, mean and
whitening arrays for all 32 corresponding seed fits. Every saved candidate was
replayed from the saved ICA transform (maximum discrepancy below 3.98e-13
microvolts); original-filter crops, timing, protected inputs and output hashes
were verified. All 210 tests passed, including 27 candidate-processing tests.

Scientific artifact validation remains false. No full-dataset candidate run,
new feature table, changed EEG/questionnaire inference, model retraining or app
replacement was performed. All 352 active trials and original raw files remain
unchanged. Current interpretation and limitations are in the
[experiment guide](docs/ICA_PREPROCESSING_EXPERIMENT.md).

## Descriptive candidate evidence and signal-impact audit

The separate [evidence module](tactisense/preprocessing/eeg_ica_evidence.py)
assessed all 191 components across the two corrected eight-record profiles.
All 16 trial/profile rows were retained and completed. Seven candidate plots
describe removal decisions affecting four distinct recordings, not seven
independent trials or participants. No ICA was refitted and no questionnaire
target or model error was loaded.

The two distinct eye-labelled candidates have frontal-heavy template maps and
approximately 67-83% component power in 1-4 Hz, consistent with but not independent
proof of an ocular interpretation. Muscle-labelled candidates are less uniform:
one has about 55% alpha-plus-beta power; another is dominated by delta with a
pronounced transient. Frequency content alone does not establish neural versus
artifact origin. No label was independently validated by this audit.

The audit separates filter-to-CAR and CAR-to-candidate effects. It exports all
4,480 channel/period/band changes and 4,480 signed delta-feature changes. Among
affected pilot recordings/sensors, touch alpha changes range from approximately
-61.5% to +115.7%, and beta from -75.3% to +197.2%. These can be material changes
to study features, not accuracy measurements or proof of neural damage/recovery.
The largest beta increase was independently checked using the cross-spectral
power identity: removal can increase power when cross terms are negative.

All 223 tests passed, including 13 evidence tests. An independent SciPy calculation
verified all 4,480 band-comparison rows against saved arrays; coverage, component
power partitions, source/model/experiment hashes and the spectral identity were
also checked. Retained-component reconstruction is a linear algebra check, not
biological proof that neural activity was preserved.

No new removal policy was adopted, no trials were excluded and no full-dataset
preprocessing, feature replacement, statistics rerun, model training or application
change occurred. See [current findings and next option](docs/ICA_CANDIDATE_EVIDENCE.md)
and the private [evidence report](data/derived/ica_candidate_evidence_v1/EVIDENCE_REPORT.md).

## 2026-12-02: separate all-trial ocular-only comparison completed

Implemented the approved [ocular-only experiment](docs/OCULAR_ONLY_COMPARISON.md)
using a fixed rank-profile ICA policy, with muscle-labelled candidates retained
and interpolation disabled. The original filter-only, CAR-only and ocular-only
branches each contain all 352 trials from 22 participants. No trial or sample
was excluded. Original full-record filtering and all 420 original spectral
features per trial reproduced exactly.

Eye-candidate removal was applied to 77 components in 73 trials. Another 261
trials had no eligible eye candidate and retained CAR. Eighteen candidates
exceeded the unchanged signal-energy guard and also retained CAR; they were not
counted as successful corrections. All 704 seed fits met an observed optimizer
stopping criterion. No analysis interval had an exact-flat channel under the
fixed rule. These are provisional candidate labels, not verified artifact truth.

All 231 tests passed. Independent direct SciPy calculations verified 443,520
exported spectral values; all 73 applied transforms replayed within 4.55e-13
microvolts. All 755 protected input/code hashes and 1,064 output hashes matched.
Dependencies passed `pip check`. The Python fact-grounded checks distinguished
numerical reproduction from claims of scientific artifact validity or better
prediction performance.

Raw recordings, questionnaires, the active dataset pointer, existing EEG and
questionnaire statistics, prediction bundles and Streamlit were not changed.
No new model training or prediction-performance evaluation was performed.
See the private [completed comparison report](data/derived/ocular_only_comparison_v1/COMPARISON_REPORT.md).

## 2026-12-02: matched preprocessing/SVR evaluation completed

The approved [matched SVR comparison](docs/SVR_PREPROCESSING_COMPARISON.md)
evaluated filter-only, CAR-only and ocular-only features using the exact original
22 outer participant-held-out folds, five inner participant-group folds and
36-candidate SVR grid. Every branch used all 352 trials, all 140 EEG deltas and
the same six untransformed targets. Training-only mean/median dummies were
included. There were 396 branch/target/participant tasks, zero failed outer
models, zero invalid candidates and no excluded trials. No test-driven grid or
branch-selection rule was introduced.

Ocular-only mean MAE improved slightly for fear (1.0774 to 1.0615), stress
(1.0303 to 1.0189), relaxation (1.4709 to 1.4646) and liking (1.5104 to 1.5038).
It worsened for pleasantness (1.3897 to 1.3943) and comfort (1.5197 to 1.5421).
Relaxation, liking and pleasantness still did not outperform both constant
benchmarks. Median participant R2 was negative for all six ocular targets.
These are small, mixed descriptive changes, not proof of reliable EEG prediction
or independently validated artifact correction. No new policy was adopted.

The Python fact-grounded checks verified the existing evaluator and actual
runtime outputs, with added synthetic tests for branch alignment, held-out target
invariance, strict schemas, complete failure positions and original prediction
reproduction. All 238 tests passed. Independent selected-SVR refits and direct
constant calculations exactly replayed all 19,008 held-out predictions; the
filter-only branch also exactly reproduced 6,336 historical predictions.
All 71,676 training-only SVR scaler checks, 54 performance-summary rows and
1,188 paired participant rows passed independent calculation checks. All 1,838
protected hashes and 406 output hashes matched, and dependencies passed checks.

Raw data, questionnaires, previous statistics, the active dataset pointer,
Streamlit and saved deployment models remain unchanged. This separate experiment
does not train or deploy a final application model. Full private results:
[SVR comparison report](data/derived/preprocessing_svr_comparison_v1/SVR_COMPARISON_REPORT.md).

## 2026-12-02: three-family comparison and model choice completed

The user requested comparing three models rather than only preprocessing
variants. The separate [three-model experiment](docs/THREE_MODEL_COMPARISON.md)
compared Ridge, SVR and random forest on the same fixed ocular-only features,
all 352 trials, six targets and exact original participant-separated nested
folds. Original grids and the 200-tree forest were retained. Hash-verified SVR
and benchmark calculations were reused; Ridge and forest were freshly fitted.
All 132 target/person tasks completed with no failed base outer models or
invalid candidates.

The single-family choice rule was frozen before this run: lowest equal-target
mean of six participant-balanced outer MAEs. It selects **SVR**, with macro MAE
1.3309 versus forest 1.3421 and Ridge 1.3531. SVR has the lowest mean MAE for five
targets; liking favours forest (1.4672 versus SVR 1.5038 and Ridge 1.4758).
The choice is metric-specific: macro RMSE favours forest (1.5467 versus Ridge
1.5754 and SVR 1.5809). Small outer-score differences do not establish a reliable
emotion predictor or independently validate this final, post-comparison choice.

A separately evaluated inner-only family-selection policy chose SVR in 98
outer target/person folds and forest in 34. Outer test errors never chose that
policy's family; chosen-family outer failures would not trigger a substitute.
No new deployment bundle was trained and Streamlit, previous analyses, saved
models, raw data and the active pointer were not changed.

All 247 tests passed. A Windows native-versus-POSIX provenance-key mismatch was
caught before processing, corrected using resolved paths, and regression-tested.
Following the Python fact-grounded workflow, independent selected-model refits
and direct baseline/policy calculations exactly replayed all 12,672 predictions,
including 6,336 cached values. All 27,984 training-only scaler positions and 36
summary rows, the macro ranking and every target choice passed independent
checks. All 2,246 protected hashes and 143 output hashes matched; dependency
checks passed. This is computation verification, not external validation.

Private deliverables: [comparison report](data/derived/ocular_three_model_comparison_v1/MODEL_COMPARISON_REPORT.md)
and [model selection](data/derived/ocular_three_model_comparison_v1/model_selection.json).

## 2026-12-03: uniform ocular-SVR Streamlit integration completed

The user approved integrating the selected uniform SVR family and its matching
preprocessing. The current default is the separate numeric
[ocular-SVR bundle](data/derived/prototype_ocular_svr_v1/), ID `dcc76ed40f86a847`.
Six separately fitted SVRs use the frozen ocular-only features. Full-data tuning
uses the original 36 candidates and five shuffled participant-group folds, with
training-only scaling. Numeric export matches sklearn within 2.58e-14 points on
the fitting rows and separate probes; fit checks are not performance estimates.

Uploads now use the same full-record filter, CAR and two-seed guarded eye-only
candidate processing. Muscle candidates are retained and interpolation is off.
Runtime configuration, package versions and preprocessing code hashes must match
the model. Unknown configurations do not silently fall back to filter-only X.
The performance page reads the matched ocular Ridge/SVR/forest evaluation and
supports both MAE and RMSE. Exact known files/timings replay ocular-branch held-out
SVR results, not all-data predictions. Different model identities clear stale
results/history. The UI remains English and has no old/new version selector.

All 255 tests passed. An initial Windows HTTP connection-abort was retained as a
failed test run; the affected tests and subsequent complete suite passed without
changing or masking the HTTP behavior. Following the Python fact-grounded checks,
the explicit [application parity audit](data/derived/ocular_svr_app_validation_v1/validation_summary.json)
recomputed every one of the 352 original EDFs through the application extractor.
All 49,280 delta features matched exactly, maximum discrepancy 0; processing
statuses matched all 73 applied candidates, 261 no-eligible-eye CAR and 18 guarded
CAR cases. No trial was excluded and all 2,404 protected hashes remained unchanged.

The local browser and real-bundle Streamlit interaction tests verified six SVR
cards, exact new MAE/RMSE tables and matching held-out replay. Synthetic unknown
upload, changed-timing training-file scope and waveform-free JSON export checks
passed. This confirms integration, not calibrated confidence, artifact truth,
real-time capability or improved scientific generalisation.

The server runs at localhost:8501. Original data, questionnaires, prior statistics,
the active research pointer and historical numeric bundles remain unchanged.
Ignored local data/models were not deleted under the mistaken assumption that
Git retains them. No commit or public push was made. See the
[integration guide](docs/OCULAR_SVR_APPLICATION.md) for details and reproduction.

## Revised English Word report and matching EEG statistics — 2026-12-03

The separate [revised report draft](Report/FYP_REPORT_REVISED_DRAFT_v2.docx)
preserves the original report and prior draft. The original introduction and
literature framework, references and participant forms are retained; factual
sample descriptions and abstract are updated, Chapter 3 is rewritten, and
Chapters 4–5 report results, discussion, objective achievement and limitations.
The retained literature was not independently re-audited. Word-rendered layout
and table-of-contents pagination still require checking in Microsoft Word.

The report uses a separate [ocular statistics branch](data/derived/report_ocular_statistics_v1/)
with all 352 trials, 22 participants and the same frozen 140 ocular features as
the current model comparison/application. No raw input, original Python module,
historical result, deployment bundle or original active pointer was changed.
Private analysis copies change labels, metadata dates and import routing only;
the numerical function ASTs match the existing tested implementations.

Factorial fits: 113/140 estimable, 27 N/A, 112 accepted fits with diagnostic flags.
Primary BH counts are 3 object, 41 condition-related and 0 gender-related;
shared primary/CRV3 BH counts are 0, 29 and 0, respectively. Four gender tests
pass BY only in the sensitivity analysis, so no stable cross-method gender
effect or equivalence is claimed. Associations: 676/840 estimable, 164 N/A,
670 diagnostic-flagged fits, 6 BH and 2 BY candidates (Fear with P7/F4 relative
alpha). Association-specific CRV3 sensitivity was not run. All remain conditional
statistical outputs, not certified artifact-free or emotion-specific findings.

Source-feature alignment, 55 protected input hashes, unchanged mathematical
functions, and all planned BH/BY corrections passed checks. The standard EEG
test discovery passed 187 tests; an initial module-name invocation failed because
one test uses a discovery-relative fixture import, not because a model test failed.
The Word ZIP/XML, media relationships, preserved references and populated tables
were checked. Its [build audit](data/derived/report_rewrite_v1/report_build_audit.json)
records the source hashes. No commit, GitHub upload or source-data deletion occurred.

## Existing-folder cleanup — 2026-12-03

At the investigator's request, organization reuses the existing project folders,
without making another project or parallel source package. The single
`tactisense` package already contains ingestion, preprocessing, features,
analysis, ML and application modules; the two root Python files remain launch
entry points. Empty root `features`, `preprocessing` and `processed_eeg`
placeholders were removed after confirming they contained no files.

The optional review template moved to
[prototype/review_page.html](prototype/review_page.html); its loader and a
relocation regression test were updated. The existing personal launch note
moved to [scripts/start_streamlit.txt](scripts/start_streamlit.txt), preserving
its instructions. The overview and [project map](docs/PROJECT_MAP.md) identify
current report results separately from historical filter-only records.

All 256 tests passed, and the current ocular-SVR bundle's runtime signature
validated unchanged. Only regenerable project bytecode caches were cleared;
the virtual environment, editor settings, original recordings/questionnaires,
all report versions, numeric models, historical analysis runs and the existing
Ridge-era JSON export were preserved. Empty folders/caches can be recreated;
no unique research evidence was deleted. This cleanup has not been committed
or pushed automatically.

## Investigator-confirmed object names — 2026-12-03

The investigator supplied the fixed identity mapping, expressed consistently
as O01–O08 rather than presentation positions:

| Code | Confirmed name |
|---|---|
| O01 | Fuzzy sticks |
| O02 | Soft toy |
| O03 | Ceramic object |
| O04 | Glass object |
| O05 | Perler bead board |
| O06 | Sticky squishy toy |
| O07 | Little Monster decompression toy with hair |
| O08 | Slushie treasure-digging cup toy |

The previous report inherited an incorrect name table from the original proposal.
Names for O01, O02, O04, O06 and O08 were wrong; O03, O05 and O07 were unchanged.
The [v3 Word draft](Report/FYP_REPORT_REVISED_DRAFT_v3.docx) corrects Table 3.2,
its qualitative descriptions and the O02 pleasantness sentence. The original and
v2 are retained as history, not current object-name references. The generator's
catalog was corrected to avoid reproducing the same mistake.

A fresh comparison of all 352 questionnaire/matched-EEG/analysis records found
zero coded-identity/hash mismatches and zero rating mismatches. This establishes
record consistency, not independent observation of the physical object touched.
All 19 non-catalog Word tables are identical between v2 and v3; the 30 model MAEs
and six corrected association candidates also match their CSV sources. Eight
catalog rows, XML/media relationships and protected data/model/style hashes pass
[read-back checks](data/derived/report_rewrite_v1/report_readback_validation_v3.json).
Only the Word document XML changed between versions; all other OOXML parts were
preserved. No trial recoding, statistics rerun, retraining, CSS change or public
push was performed. Word-rendered pagination remains unverified.
