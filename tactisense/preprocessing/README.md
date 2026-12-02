# EEG preprocessing code

[Project map](../../docs/PROJECT_MAP.md) | [Quick start](../../docs/QUICKSTART.md)

This folder contains existing signal preparation and quality experiments. Moving
the files here did not add a new cleaning algorithm or change any study result.
The current application still uses the original full-record 1-45 Hz filter.
Validated artifact correction has not been implemented in the active pipeline.

## Start with these modules

| Module | Purpose | Current status |
|---|---|---|
| [eeg_quality.py](eeg_quality.py) | Read calibrated EEG and calculate signal-quality metrics | Inspection, not repair |
| [eeg_pilot.py](eeg_pilot.py) | Shared 128 Hz, 1-45 Hz Butterworth forward-backward filter | Used by the current feature pipeline and app |
| [eeg_batch.py](eeg_batch.py) | Apply filtering to complete recordings and record provenance | Provisional preparation, not artifact-free certification |
| [eeg_all_data.py](eeg_all_data.py) | Keep the full confirmed analysis intervals for all 352 trials | Current inclusion policy |
| [eeg_feasibility.py](eeg_feasibility.py) | Check acquisition exports, signal properties and reconstruction | Diagnostic only |
| [eeg_ica_stability.py](eeg_ica_stability.py) | Test repeated FastICA initialization | Diagnostic only; no components removed |
| [eeg_ica_cleaning.py](eeg_ica_cleaning.py) | Separate average-reference, extended Infomax and ICLabel candidate processing | Corrected numerical gate; experimental removals in small pilots, not the active app |
| [eeg_ica_evidence.py](eeg_ica_evidence.py) | Maps/spectra, saved-transform checks and full per-band impact tables | Descriptive same-data audit; not independent artifact validation |

Timing is resolved by [eeg_timing.py](../ingestion/eeg_timing.py). Spectral features
are computed separately in [eeg_features.py](../features/eeg_features.py).
Questionnaire parsing is in [questionnaires.py](../ingestion/questionnaires.py).

## Historical or optional experiments

- [eeg_artifacts.py](eeg_artifacts.py): amplitude-screening scenarios.
- [eeg_automated.py](eeg_automated.py): historical consensus-subset experiment;
  not the current all-trial policy.
- [eeg_review.py](eeg_review.py): optional historical pilot-review page and
  interval assessment; not a mandatory supervisor-review workflow.

These modules are not additional automatic cleaning stages in the Streamlit app.
The reference notebook informed a separate ICA/ICLabel candidate experiment, not
a validated cleaning pipeline. Its rank-based and 99%-variance pilots each
processed the same eight outcome-blind selected recordings. An initial software
gate incorrectly interpreted MNE's returned counter as failure; those v1 status
conclusions are superseded. Corrected v2 checks observed all 16 seed fits per
profile meet an official optimizer stopping criterion.

The 99%-variance setting retained 9-13 fitted components; unmodeled PCA dimensions
are retained during reconstruction, not silently discarded. The rank profile
experimentally removed one candidate component in each of three recordings;
the variance profile did so in four. The remaining recordings were CAR-only with
no agreed eligible component. All corresponding v1/v2 fitted transforms were
verified exactly equal: the correction changed the gate, not the ICA settings.

Neither profile is independently validated for artifact identity or brain-signal
preservation. The counts are not prediction accuracy, and more removals do not
establish a better method. Do not promote the experiment to full-dataset cleaning
merely because the numerical checks pass.

The pilot is an engineering check, not a reduction of the 352-trial study sample.
All original recordings, active features, statistics and app models remain
unchanged. No all-data cleaning-versus-prediction comparison was run.

See [the experiment guide](../../docs/ICA_PREPROCESSING_EXPERIMENT.md) for exact
scope, safeguards, dependencies and commands.

The [subsequent evidence audit](../../docs/ICA_CANDIDATE_EVIDENCE.md) examines
all 191 components and separates reference effects from candidate removal.
Some labels remain ambiguous and some research-frequency powers change markedly;
no new removal rule or full-dataset method was adopted by that audit.

## Commands and imports

The separate [ocular-only comparison](../../docs/OCULAR_ONLY_COMPARISON.md)
uses all 352 trials with filter-only and CAR-only controls. Muscle candidates
are retained, interpolation is disabled and failures remain explicit. It does
not promote outputs to the active analysis or retrain prediction models.

From the project root, existing CLI commands remain available through
`python main.py --help`. Do not execute a package source file by its pathname;
use its module entry point where provided:

```powershell
& '.venv/Scripts/python.exe' -m tactisense.preprocessing.eeg_feasibility --help
& '.venv/Scripts/python.exe' -m tactisense.preprocessing.eeg_ica_stability --help
```

Use package imports in new Python code:

```python
from tactisense.preprocessing.eeg_pilot import filter_recording
```

Do not use a preprocessing command merely to start the app. Processing can create
private outputs and must use an explicitly chosen, fresh output directory.
