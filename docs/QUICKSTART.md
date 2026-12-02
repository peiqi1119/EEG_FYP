# Quick start

[Overview](../README.md) · [Project map](PROJECT_MAP.md) · [Data policy](DATA_POLICY.md)

All commands below are run from the project root. Use the project virtual
environment rather than an unrelated global Python installation.

## Open the current application

```powershell
& '.venv/Scripts/python.exe' main.py serve-prototype
```

Open <http://127.0.0.1:8501/>. Stop the server with Ctrl+C. This starts the current
Streamlit application, not the legacy HTML review page or the old HTTP server.
The default is uniform SVR with its matching ocular-only preprocessing; no
new/old model selector is shown. See the [integration record](OCULAR_SVR_APPLICATION.md).
Do not start a duplicate server if one is already running on the same port.

For another port:

```powershell
& '.venv/Scripts/python.exe' main.py serve-prototype --port 8502
```

Use **Try a held-out example** for a known example, or upload an EDF with its
event CSV and review the prediction-source label. Actual questionnaire scores
are available only for recognized held-out examples. The app predicts six
continuous ratings; its scores are not confidence percentages. See the
[prototype guide](../prototype/README.md) for timing requirements and limitations.

## Common operations helper

[project.py](../scripts/project.py) resolves paths from its own location, so it
does not depend on the current working directory. It uses the existing project
virtual environment; it is a Python script, not an unsigned PowerShell script.

```powershell
& '.venv/Scripts/python.exe' scripts/project.py run
& '.venv/Scripts/python.exe' scripts/project.py run --port 8502
& '.venv/Scripts/python.exe' scripts/project.py test
& '.venv/Scripts/python.exe' scripts/project.py test --pattern test_streamlit_app.py
& '.venv/Scripts/python.exe' scripts/project.py check
& '.venv/Scripts/python.exe' scripts/project.py run --dry-run
```

- `run`: launch the existing Streamlit command. A relative model path is resolved
  relative to the project, not your terminal's directory. The default is the
  uniform ocular-SVR bundle. Model overrides are for explicit historical reproduction.
- `test`: run synthetic tests without regenerating study outputs. A nonzero test
  exit code is returned to the caller.
- `check`: show the analysis CLI help and run `pip check`; it does not train,
  process private data, install packages or certify scientific conclusions.
- `--dry-run`: show the resolved interpreter, working directory and argument arrays
  without starting child commands, a browser or a server.

The equivalent direct Python commands remain available; no shell execution-policy
changes are needed.

## Direct verification

```powershell
& '.venv/Scripts/python.exe' main.py --help
& '.venv/Scripts/python.exe' -m pip check
& '.venv/Scripts/python.exe' -m unittest discover -s tests -v
```

The existing VS Code tasks can also launch the application. The model-preparation
task is not required for ordinary startup and must not be run into an existing
model directory. The repository's [requirements](../requirements.txt) are pinned;
do not upgrade them while merely organizing files.

## Environment setup

Only for a new authorized checkout without an existing environment:

```powershell
py -3.12 -m venv .venv
& '.venv/Scripts/python.exe' -m pip install -r requirements-preprocessing.txt
```

The tested interpreter is Python 3.12.10. Installation is not performed by the
helper. The current ocular application requires the pinned optional ICA/ONNX
dependencies as well as the core requirements. Do not replace a working
environment simply to follow this example.
Private data and saved numeric models are not downloaded from GitHub. Obtain
authorized inputs separately; never publish questionnaires or raw EEG to make
a source-only checkout appear complete.

## Research commands are not startup commands

The analysis CLI contains extraction, preparation, statistics and training
commands. These may be expensive, require private inputs, protect nonempty
outputs and in some cases update the active-analysis pointer. Do not run the
entire workflow whenever you start the prototype. Read the
[workflow reference](WORKFLOW_REFERENCE.md) and use a new versioned output
directory when intentionally reproducing a stage. Older commands describe
historical policies and are not permission to exclude trials.
