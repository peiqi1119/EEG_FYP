# Project map

[Overview](../README.md) · [Quick start](QUICKSTART.md) · [Data policy](DATA_POLICY.md)

## Code ownership by purpose

Python implementation modules live in the `tactisense` package, grouped by purpose.
The root CLI and Streamlit entry points remain stable. Internal imports use the
package paths below; original data, saved models and historical results stay put.

There is one project root, `EEG_FYP`, and one importable Python package,
`tactisense`. The package is not a second application folder. Reuse the existing
purpose folders below; do not maintain duplicate root-level module collections.

## Current report and results: open these first

| Need | Location |
|---|---|
| Latest English Word report | [Corrected object-name report](../Report/FYP_REPORT_REVISED_DRAFT_v3.docx) |
| Refreshed RQ2–RQ4 EEG statistics on ocular features | [Report statistics](../data/derived/report_ocular_statistics_v1/) |
| Questionnaire object findings | [RQ1 outputs](../data/derived/rq1_questionnaire_objects_v1/) |
| Questionnaire condition and gender findings | [Questionnaire comparisons](../data/derived/questionnaire_condition_gender_v1/) |
| Current three-model comparison | [Ocular model comparison](../data/derived/ocular_three_model_comparison_v1/) |
| Current six-SVR application model | [Ocular SVR bundle](../data/derived/prototype_ocular_svr_v1/) |
| Other private and historical outputs | [Private output index](../data/derived/INDEX.md) |

The JSON in [results/](../results/) is a user-exported prediction, not source code,
training data, an application folder or a new model. Preserve exports unless the
user specifically wants their contents removed. Old run folders are not deemed
duplicates merely because they have similar names.

The investigator confirmed fixed object identities: O01 Fuzzy sticks; O02 Soft
toy; O03 Ceramic object; O04 Glass object; O05 Perler bead board; O06 Sticky
squishy toy; O07 Little Monster decompression toy with hair; O08 Slushie
treasure-digging cup toy. These are identities, not presentation order. The
original proposal and v2 draft contain a superseded name table; use v3. This
label correction does not reassign trial IDs, alter ratings or refit models.

### Entry points and application

| File | Responsibility |
|---|---|
| [main.py](../main.py) | Stable CLI wrapper; dispatches to the packaged questionnaire/command module |
| [streamlit_app.py](../streamlit_app.py) | Stable UI wrapper; delegates to the packaged Streamlit application |
| [streamlit_launcher.py](../tactisense/app/streamlit_launcher.py) | Launch Streamlit with the current interpreter and local-only address |
| [prototype_app.py](../tactisense/app/prototype_app.py) | Shared input/timing checks, feature extraction, prediction/replay engine; also legacy HTTP serving |
| [prototype_selected_model.py](../tactisense/ml/prototype_selected_model.py) | Shared numeric SVR/forest persistence and compatibility with historical bundles; current default points to ocular SVR |
| [prototype_ocular_model.py](../tactisense/ml/prototype_ocular_model.py) | Current uniform-SVR bundle training and strict runtime parity with the evaluated ocular-only preprocessing |
| [prototype_model.py](../tactisense/ml/prototype_model.py) | Preserved Ridge model implementation and shared numeric helpers |

Additional implementation entry points:

- [questionnaires.py](../tactisense/ingestion/questionnaires.py): Word parsing and research-command dispatch.
- [streamlit_app.py](../tactisense/app/streamlit_app.py): English Streamlit interface.
- [paths.py](../tactisense/paths.py): shared project-root resolution.

### Source verification, timing and signal preparation

See the [preprocessing folder guide](../tactisense/preprocessing/README.md) first
for the difference between active filtering and diagnostic/historical tools.

| File | Responsibility |
|---|---|
| [eeg_audit.py](../tactisense/ingestion/eeg_audit.py) | EDF header inventory, hashes, duplicate comparison and trial matching |
| [eeg_timing.py](../tactisense/ingestion/eeg_timing.py) | Actual-marker precedence and confirmed timing fallbacks |
| [eeg_quality.py](../tactisense/preprocessing/eeg_quality.py) | Calibrated EEG import and raw signal metrics; no automatic repair |
| [eeg_pilot.py](../tactisense/preprocessing/eeg_pilot.py) | Shared 1–45 Hz filter and pilot comparisons |
| [eeg_batch.py](../tactisense/preprocessing/eeg_batch.py) | All-recording provisional filtering and processing manifests |
| [eeg_all_data.py](../tactisense/preprocessing/eeg_all_data.py) | Current policy retaining all 352 trials and their full analysis intervals |
| [eeg_features.py](../tactisense/features/eeg_features.py) | Welch band powers and touch-minus-reference predictors |
| [eeg_dataset.py](../tactisense/features/eeg_dataset.py) | Strict feature/target joins, source-cell verification and frozen dataset snapshot |

### Descriptive and research-question analyses

| File | Responsibility |
|---|---|
| [eeg_descriptives.py](../tactisense/analysis/eeg_descriptives.py) | Participant-aware summaries, charts and quality/timing tables |
| [eeg_rq1.py](../tactisense/analysis/eeg_rq1.py) | Questionnaire object comparisons and paired permutation tests |
| [eeg_condition_gender.py](../tactisense/analysis/eeg_condition_gender.py) | Subjective condition and exploratory gender comparisons |
| [eeg_mixed_models.py](../tactisense/analysis/eeg_mixed_models.py) | EEG factorial mixed models and numerical validation guards |
| [eeg_sensitivity.py](../tactisense/analysis/eeg_sensitivity.py) | Separate participant-cluster factorial sensitivity analysis |
| [eeg_rating_associations.py](../tactisense/analysis/eeg_rating_associations.py) | EEG/questionnaire association models |

### Prediction evaluation and exploratory diagnostics

| File | Responsibility |
|---|---|
| [eeg_ml.py](../tactisense/ml/eeg_ml.py) | Original participant-separated Ridge/SVR/forest evaluation plus constant baselines |
| [eeg_ml_exploration.py](../tactisense/ml/eeg_ml_exploration.py) | Separate fixed feature/PLS/Elastic Net experiment; not the live app |
| [eeg_preprocessing_svr.py](../tactisense/ml/eeg_preprocessing_svr.py) | Matched nested participant-held-out SVR comparison of frozen filter/CAR/ocular branches; no deployment-model replacement |
| [eeg_model_comparison.py](../tactisense/ml/eeg_model_comparison.py) | Ridge/SVR/forest comparison on fixed ocular features, training-only family selection and descriptive final model ranking |
| [eeg_feasibility.py](../tactisense/preprocessing/eeg_feasibility.py) | Label-blind acquisition/signal inventory; no data removal |
| [eeg_ica_stability.py](../tactisense/preprocessing/eeg_ica_stability.py) | Three-start ICA initialization diagnostic; no artifact labels or correction |
| [eeg_ica_cleaning.py](../tactisense/preprocessing/eeg_ica_cleaning.py) | Separate two-seed extended-Infomax/ICLabel candidate experiment; not the active application pipeline |
| [eeg_ica_evidence.py](../tactisense/preprocessing/eeg_ica_evidence.py) | Saved-component maps/spectra, reconstruction checks and signal-impact tables; no independent artifact certification |
| [eeg_ocular_comparison.py](../tactisense/preprocessing/eeg_ocular_comparison.py) | Independent all-352-trial filter/CAR/ocular-only comparison; no muscle removal, interpolation, model replacement or active-pointer change |

### Historical or optional quality-review tools

| File | Responsibility |
|---|---|
| [eeg_artifacts.py](../tactisense/preprocessing/eeg_artifacts.py) | Exploratory amplitude-screening scenarios |
| [eeg_automated.py](../tactisense/preprocessing/eeg_automated.py) | Historical consensus subset; not the active all-trial policy |
| [eeg_review.py](../tactisense/preprocessing/eeg_review.py) | Optional pilot review-page generation and interval-duration assessment |

The historical review tools are not a required supervisor-review workflow and
are not the current prediction prototype. Their presence does not authorize
excluding trials or presenting an automated warning as a validated artifact label.

## Supporting files and folders

| Location | Purpose / handling |
|---|---|
| [scripts/](../scripts/) | Common operation helper; no training or data processing on startup |
| [validate_ocular_app.py](../scripts/validate_ocular_app.py) | Explicit all-352-record application/preprocessing parity audit; does not retrain models or edit inputs |
| [tests/](../tests/) | Synthetic regression tests, generally named for the module they exercise |
| [prototype/README.md](../prototype/README.md) | Detailed application guide |
| [prototype/streamlit.css](../prototype/streamlit.css) | Current Streamlit styling |
| [prototype/index.html](../prototype/index.html), [app.js](../prototype/app.js), [app.css](../prototype/app.css) | Preserved legacy HTTP assets, not the Streamlit entry point |
| [review_page.html](../prototype/review_page.html) | Optional historical pilot-review template, kept with the other page assets |
| [.streamlit/config.toml](../.streamlit/config.toml) | Current local-server settings and theme; do not commit secrets |
| [requirements.txt](../requirements.txt) | Existing pinned runtime dependencies |
| [.gitignore](../.gitignore) | Existing private-data, environment and output exclusions |
| [PROGRESS.md](../PROGRESS.md) | Aggregate progress with evidence and limitations |
| [IMPLEMENTATION_TRACKER.md](../IMPLEMENTATION_TRACKER.md) | Detailed local/private tracker; not intended for a public checkout |
| [start_streamlit.txt](../scripts/start_streamlit.txt) | Existing user-owned launch note; moved without changing its instructions |
| [data/](../data/) | Private inputs, local corrections, derived results and numeric model bundles |
| [Report/](../Report/) | Original report and separate Word drafts; preserved |
| [results/](../results/) | User-exported demonstration results; preserved |
| [features/](../tactisense/features/), [preprocessing/](../tactisense/preprocessing/) | The only active feature/preprocessing module folders; the empty root placeholders were removed |

The virtual environment and editor settings stay in their existing folders.
Empty root placeholders and disposable project bytecode caches may be removed;
the interpreter can regenerate caches. Raw data, historical runs, models,
reports and exported predictions are not removed as part of source organization.

## Current data workflow

1. Source questionnaire verification plus EDF audit and timing.
2. Full-record provisional filtering, with no artifact-free certification.
3. Current all-trial manifest and spectral features.
4. Frozen predictor/target/metadata snapshot.
5. Descriptive analyses, research-question statistics and grouped ML evaluation.
6. Separately prepared numeric prediction bundle, used by the Streamlit engine.

Diagnostics and old subsets are separate branches, not extra automatic cleaning
steps in the live application. The private [output index](../data/derived/INDEX.md)
identifies the current output folders without moving them.

## How to maintain this organization

Update this map when adding package modules. Use absolute package imports, not
`sys.path` modifications. Keep only launch wrappers at the project root.

The supported commands `python main.py ...` and `python -m streamlit run
streamlit_app.py` still work. Direct diagnostic scripts now run as modules, for
example `python -m tactisense.preprocessing.eeg_feasibility --help`.
Old flat imports such as `from eeg_pilot import ...` must be updated to
`from tactisense.preprocessing.eeg_pilot import ...` in personal scripts.

Source hashes in old result manifests describe the source used for those old
runs. They are historical evidence, not checksums of the reorganized package;
do not rewrite them or silently recompute the study to make them match.

Private one-off validation, plotting and draft-building scripts already stored
inside versioned result folders are retained there as historical run evidence.
They are not active package entry points. Some use old flat imports or original
working directories; do not rerun them unchanged. Adapt a separate working copy
to the current package and fresh output paths if a new validation run is needed.
