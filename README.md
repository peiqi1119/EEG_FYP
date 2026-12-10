# TactiSense — EEG FYP

An English-language, local Streamlit prototype and reproducible EEG research
pipeline. Explanations in chat may be Chinese; project code and documentation
remain English. This is offline research software, not a validated emotion
detector, real-time EEG device application or clinical service.

## Start here

| What you need | Open |
|---|---|
| Run the application or tests | [Quick start](docs/QUICKSTART.md) |
| Understand every code module and folder | [Project map](docs/PROJECT_MAP.md) |
| Detailed analysis commands and implementation history | [Workflow reference](docs/WORKFLOW_REFERENCE.md) |
| Current verified progress | [Progress](PROGRESS.md) |
| Input requirements and prototype behavior | [Prototype guide](prototype/README.md) |
| What stays private and what must not move | [Data and maintenance policy](docs/DATA_POLICY.md) |

## Run the prototype

### 1. Get the source code

On Windows, install Git and Python 3.12, then run these commands in PowerShell:

```powershell
git clone https://github.com/peiqi1119/ECG_FYP.git EEG_FYP
Set-Location EEG_FYP
```

If you already have the project locally, open PowerShell in its root directory.

### 2. Set up Python and check the source

Create the virtual environment and install the pinned dependencies. If you
already have a working project environment, skip the first two commands.

```powershell
py -3.12 -m venv .venv
& '.venv/Scripts/python.exe' -m pip install -r requirements-preprocessing.txt
& '.venv/Scripts/python.exe' -m pip check
& '.venv/Scripts/python.exe' -m unittest discover -s tests -v
```

The tests use synthetic inputs and can run from the GitHub checkout.

### 3. Set up the research demo

The prediction workflow requires authorized local research files. Obtain the
prepared project runtime files from the project author and preserve their
relative paths under `data/`. The app needs the default model bundle at
`data/derived/prototype_ocular_svr_v1/`, the matching frozen analysis and
evaluation files referenced by the manifests, and the trial timing manifest
under `data/derived/eeg_timing_v3/`. The built-in examples also require their
original EDF recordings under `data/raw_eeg/`. GitHub provides the source code
and synthetic tests. Use the authorized local copy for the research demo.

### 4. Launch and try a prediction

From the project root:

```powershell
& '.venv/Scripts/python.exe' main.py serve-prototype
```

Open <http://127.0.0.1:8501/> and keep the terminal running. Ctrl+C stops it.
In the app, select **Blindfolded · O01**, click **Try a held-out example**, and
enable **Compare with actual questionnaire ratings** to see the six predictions
alongside the recorded ratings. For the EDF upload workflow, follow the
[prototype guide](prototype/README.md#demonstrate-the-application).
An optional location-independent Python helper is also available:

```powershell
& '.venv/Scripts/python.exe' scripts/project.py run
& '.venv/Scripts/python.exe' scripts/project.py test
& '.venv/Scripts/python.exe' scripts/project.py check
```

The helper does not install packages, retrain models or rebuild datasets. Use
`--dry-run` to inspect its commands without executing them. The helper uses Python
directly and does not require changes to PowerShell execution policies.

## Current analysis and prototype

- All **352 formal trials / 22 participants** remain included, with 128 Hz EEG.
- The revised report and current application use the frozen ocular branch:
  **1–45 Hz filtering, average reference and guarded ocular-candidate processing**.
  Refreshed report statistics are separate from historical filter-only results;
  the original research pointer remains a preserved snapshot. Muscle candidates
  and every trial are retained. This is not artifact-free certification.
- The application now uses **SVR for all six ratings**, selected by six-target
  mean MAE in the fixed ocular-only Ridge/SVR/forest comparison. That small,
  post-comparison advantage is not independent validation of the final choice.
- Exact known recording/timing examples replay saved participant-held-out
  predictions. Other uploads do not automatically establish new-person validation.
- Historical gains over constant benchmarks are small. The exploratory
  PLS/Elastic Net comparison did not consistently improve the current policy.
  The app uses the later, guarded ocular-only policy, not the earlier exploratory
  eye-and-muscle removal pilots.
- The verified suite is recorded in the [progress log](PROGRESS.md). Tests establish software behavior,
  not emotion-prediction accuracy. See [progress](PROGRESS.md) for evidence.

## Where things live

The current default is the uniform ocular-SVR bundle; see the
[application integration record](docs/OCULAR_SVR_APPLICATION.md).
Historical filter-only Ridge, mixed-family and SVR-preview bundles remain private
research records, not version choices in the interface. Git does not back up
ignored recordings or saved models; no such material was deleted.

A separate [ICA preprocessing experiment](docs/ICA_PREPROCESSING_EXPERIMENT.md)
now implements notebook-inspired candidate processing. A mistaken interpretation
of MNE's returned counter was corrected. The corrected eight-record pilots pass
numerical checks and produce some candidate removals, not validated artifact
repair. They did not replace the app or change the all-352-trial analysis.

The subsequent [all-trial ocular-only experiment](docs/OCULAR_ONLY_COMPARISON.md)
retains all 352 trials with separate filter-only and CAR-only controls. Its
[matched SVR comparison](docs/SVR_PREPROCESSING_COMPARISON.md) uses the original
participant-separated nested folds; neither experiment automatically replaces
the active application or establishes independent artifact validation.

The separate [three-model comparison](docs/THREE_MODEL_COMPARISON.md) compares
Ridge, SVR and random forest on the same ocular-only features. It records a
single-family ranking, per-target winners and a training-only inner-family
selection policy, without silently changing the deployed prototype.

```text
EEG_FYP/
  main.py                 Stable research-command entry point
  streamlit_app.py        Stable Streamlit entry point
  tactisense/
    ingestion/            Questionnaires, EDF audit and event timing
    preprocessing/        Filtering, signal checks and artifact experiments
    features/             Band-power extraction and dataset assembly
    analysis/             Descriptives and research-question statistics
    ml/                   Model evaluation, training and numeric persistence
    app/                  Streamlit UI, launch helper and prediction engine
    paths.py              Shared project resource paths
  docs/                   Quick start, code map, workflow and data policy
  scripts/                Optional Run / Test / Check helper
  tests/                  Synthetic regression tests
  prototype/              Prototype guide, Streamlit CSS and legacy web assets
  .streamlit/             Local-server configuration
  data/                   Private recordings, questionnaires, models and outputs
  Report/                 Private original Word report and separate drafts
  results/                Private user-exported demonstration results
```

Python implementations are grouped by purpose; root launch commands remain
compatible. Internal imports now use `tactisense.*` (see the project map).
`tactisense/` is the single importable source package inside this project, not a
second project or dataset. Do not create parallel root-level preprocessing or
feature folders; use the existing package subfolders. Page templates belong in
`prototype/`, and operation helpers and the personal launch note in `scripts/`.
Research data, numeric models and historical outputs have not been relocated or
recomputed. Organization is not a new artifact-cleaning implementation.

## Source-only GitHub checkout

Install the pinned [requirements](requirements.txt) in a Python 3.12 environment
for the tested setup; see [environment setup](docs/QUICKSTART.md#environment-setup).
Private inputs and numeric model bundles are intentionally excluded from Git.
A source-only checkout can run synthetic tests but cannot reproduce private
study results or run the prepared research demo without authorized local inputs.
Nothing is automatically committed or pushed by the helper.
