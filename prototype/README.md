# TactiSense — Streamlit EEG Research Prototype

The primary prototype is an English-language Streamlit application. It runs locally,
not as a live-device application or a validated emotion detector. The optional
artifact-review page is a separate diagnostic tool, not the prediction application.

## Start

In PowerShell from the project root:

```powershell
& '.venv/Scripts/python.exe' main.py serve-prototype
```

Open <http://127.0.0.1:8501/>. Keep the terminal running; Ctrl+C stops the service.
An alternative direct launch is:

```powershell
& '.venv/Scripts/python.exe' -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

Use `--port 8502` with the project launcher if 8501 is occupied.
The checked-in [.streamlit configuration](../.streamlit/config.toml) binds to
127.0.0.1, disables usage telemetry and keeps CORS/XSRF protection enabled.
This is not a public production service; do not expose it to the Internet.

## Environment and private inputs

### Current model and historical records

The default is the uniform ocular-SVR bundle: SVR for all six ratings, with
matched full-record filtering, average reference and guarded eye-candidate
processing. The interface has no old/new model selector. The earlier filter-only
Ridge, mixed-family and SVR-preview bundles remain local research records; they
are not the current performance source. See the
[integration record](../docs/OCULAR_SVR_APPLICATION.md).

Use the main EEG `.edf`, not a `.md.edf` companion without the required channels.

### Existing environment and bundle preparation

Install the pinned [preprocessing requirements](../requirements-preprocessing.txt)
in the project environment; these include core dependencies and ICA/ONNX.
The private supervisor checkout includes the ocular-SVR numeric bundle, frozen
inputs and three EDF recordings needed to run the built-in examples.

To prepare another model, finish the existing data workflow first, then use an
empty versioned directory:

```powershell
& '.venv/Scripts/python.exe' main.py prepare-selected-prototype-model --output data/derived/prototype_ocular_svr_v2
& '.venv/Scripts/python.exe' main.py serve-prototype --model data/derived/prototype_ocular_svr_v2
```

The launcher passes the absolute model path through `EEG_PROTOTYPE_MODEL`.
Direct Streamlit launches use the ocular-SVR v1 bundle unless that environment
variable is set. Nonempty model directories are never overwritten.

After changing the default model or updating code, stop an already-running server
with Ctrl+C, restart the command and reload the browser. Old sessions/resources
may otherwise keep the previous model. Restarting clears temporary session history.

## Demonstrate the application

1. Select a held-out example and click **Try a held-out example** to see actual
   EEG, six saved predictions, and an optional comparison with questionnaire
   scores. The default model's three examples had the lowest average error
   across the six ratings.
2. Or upload one touch experiment: continuous EDF, 14 study EEG channels,
   128 Hz, microvolts, at most 32 MB and 600 seconds.
3. Add an event CSV with `type,latency` columns, seconds, exactly one `touch`
   and one `stop`, maximum 256 KB. The file picker allows up to 1 MB but the
   application enforces the stricter 256 KB processing limit.
4. For missing or ambiguous events, choose **Manual confirmation** and confirm
   the actual start/stop. Use 4–14 s only for the confirmed no-marker study trials.
   The reference period is at most four seconds before touch, at least three
   seconds; touch must last at least six seconds.
5. Click **Analyze & predict**. Explore Fear, Stress, Relaxation, Liking,
   Pleasantness and Comfort.
6. Each score card identifies its model. **Research performance** shows all three
   historical model MAEs, the configured app model per target and both constant
   benchmarks. **Session history** keeps at most five successful results in the
   current Streamlit session, not permanent storage. Restore or download results
   you want to keep. **Download result JSON** omits the raw recording and waveform.

Changing an input clears stale results. Errors return no partial predictions.

## Scientific boundaries

- Full-record 1–45 Hz filtering is followed by the exact rank-profile ocular-only
  ICA policy evaluated on all 352 trials. Muscle candidates are retained,
  interpolation is disabled and guarded CAR fallbacks remain explicit. The
  waveform shows processed samples; independent scaling/downsampling is display-only.
- Current policy: **SVR for all six ratings**, separately fitted for each target,
  not an ensemble average. It had the lowest six-target mean MAE; forest had
  lower macro RMSE and the lowest Liking MAE. The differences were small.
- This family was selected after reviewing the comparison. It is a descriptive,
  post-comparison choice, not an independently validated selection rule.
- The original 36-candidate SVR grid is retuned using five participant-group
  folds across all 22 people, then fitted to all 352 trials. Scaling is training-only.
- Exact known recording plus frozen timing: replay the saved ocular-branch
  participant-held-out SVR prediction for that target,
  not a full-data training fit. Selection warnings remain visible.
- Known training recording with different timing: explicitly in-sample only.
  Unmatched file: compute with the refitted demo bundle, but do not claim that a
  different file establishes a new participant or independent validation.
- Numeric NPZ/JSON persistence, not pickle or uploaded-model deserialization.
  SVR kernels/scalers are numeric arrays; loading uses no pickle.
  Original Ridge arrays and historical research outputs remain unchanged. The
  current bundle is saved separately, with input/output checksums, preprocessing
  software/code parity checks and a full-data grouped tuning audit.
- Raw predictions can fall outside 0–5 and are not clipped. Visual bars alone
  are limited to that range. These are continuous scores, not probabilities.
  MAE/RMSE are appropriate errors; classification accuracy/precision/recall/F1
  do not directly apply to the six continuous targets.
- Quality flags neither exclude trials nor prove artifact-free EEG. The small
  historical gains do not establish reliable emotion decoding, clinical use,
  external-population or unfamiliar-object generalisation.

## Privacy and language

Uploads go only to the local Streamlit server. Temporary imported EDF copies
are deleted after processing; originals are unchanged. Session results are held
in memory, not a persistent history database. Downloads contain predictions,
provenance and file hashes but no raw waveform. Example waveforms, ratings and
model weights remain research material; check authorisation before sharing.

Active source code, UI, runtime messages, tests and documentation are in English.
User-facing chat explanations may be Chinese. Original participant documents,
filenames and frozen historical research artifacts retain their source language.
No private data or models are added to Git.

## Verification

```powershell
& '.venv/Scripts/python.exe' -m unittest discover -s tests -v
& '.venv/Scripts/python.exe' -m pip check
```

The latest full suite has 255 passing tests. The suite covers the analysis pipeline, numeric model export, input/timing guards,
shared feature calculations, held-out/training/unmatched distinctions, Streamlit
interactions, per-target model labels/disclosure and the localhost launcher. Synthetic tests establish software
behaviour, not real emotion-prediction accuracy.

The older HTML/CSS/JavaScript files in this directory are English-language legacy
assets, retained for reproducibility. They are not the Streamlit entry point.
The optional legacy HTTP application can still be started with
`python -m tactisense.app.prototype_app` on port 8765; use Streamlit on 8501 for
the current prototype. Its implementation is in
[prototype_app.py](../tactisense/app/prototype_app.py).

For the reorganized project navigation and common-operation helper, see the
[quick start](../docs/QUICKSTART.md) and [code map](../docs/PROJECT_MAP.md).
