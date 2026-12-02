# Uniform ocular-SVR application

The user approved integrating the selected uniform SVR family and its matching
preprocessing into the English Streamlit application. The default bundle is
`prototype_ocular_svr_v1`, model ID `dcc76ed40f86a847`. There is no old/new version
selector in the interface. Historical local models and frozen research results
were preserved, not deleted or uploaded to GitHub.

## What changed

- Six separately fitted SVRs replace the mixed-family default.
- Uploads use the same full-record 1-45 Hz filter, analysis-interval average
  reference and two-seed guarded ocular-candidate policy as the training features.
- Muscle-labelled components are retained; channel interpolation is disabled.
  No eligible eye candidate or excessive candidate energy retains CAR explicitly.
- The graph shows processed analysis-interval samples with original recording
  times. Display scaling/downsampling does not enter feature computation.
- Exact known recordings/timings reproduce the ocular features and replay saved
  participant-held-out SVR predictions, not all-data training predictions.
- Unmatched or changed-timing recordings use the separately fitted numeric
  all-data bundle, with explicit evaluation-scope warnings.
- The performance page reads the matching ocular Ridge/SVR/forest comparison,
  with selectable MAE/RMSE and both EEG-free constant benchmarks.
- Changing model identity clears stale session results/history.

Runtime preprocessing configuration, implementation hashes and MNE/NumPy/SciPy/
ICLabel/ONNX versions must match the bundle. An unsupported/different processing
configuration is rejected rather than silently reverting to filter-only features.
The same numerical safety fallbacks remain valid policy outcomes, not certified
artifact repairs. Signals, predictions and performance all use the same branch.

## Training versus evaluation

Training uses the frozen 352 ocular feature rows and six original questionnaire
targets. The original 36-candidate SVR grid is retuned within five shuffled
participant-group folds (seed 42), followed by fitting all 352 rows. Numeric
kernel/scaler export is checked against sklearn on training rows and separate
probe points. These full-data fit checks are not prediction-performance estimates.

Displayed performance instead comes from the prior 22 outer participant-held-out,
five-inner-group-fold evaluation. SVR was selected by lowest six-target mean MAE
after seeing that comparison; the choice has no new independent validation.
Forest has lower macro RMSE and better Liking MAE. The small advantage does not
establish reliable emotion decoding, artifact-free EEG or clinical applicability.

The [active research pointer](../data/derived/ACTIVE_ANALYSIS.json) and prior
questionnaire/EEG statistics are unchanged. Application integration does not
retroactively replace earlier research analyses or create new participants.

## Implementation

- [Bundle training and processing contract](../tactisense/ml/prototype_ocular_model.py)
- [Safe numeric persistence](../tactisense/ml/prototype_selected_model.py)
- [Shared prediction/replay engine](../tactisense/app/prototype_app.py)
- [English Streamlit interface](../tactisense/app/streamlit_app.py)
- [Ocular bundle and parity tests](../tests/test_prototype_ocular_model.py)
- [Explicit all-record parity audit](../scripts/validate_ocular_app.py)

Existing launch command:

```powershell
& '.venv/Scripts/python.exe' main.py serve-prototype
```

Open <http://127.0.0.1:8501/>. No retraining is needed at startup. A source-only
checkout lacks the private model/data; the pinned
[preprocessing dependencies](../requirements-preprocessing.txt) are also required.
Do not install into an unrelated Python environment or expose the server publicly.

Explicit reproduction requires fresh output folders:

```powershell
& '.venv/Scripts/python.exe' -m tactisense.ml.prototype_ocular_model --output data/derived/prototype_ocular_svr_repeat_v1
& '.venv/Scripts/python.exe' -m scripts.validate_ocular_app --output data/derived/ocular_svr_app_validation_repeat_v1 --workers 4
```

The validator recomputes all 352 original EDFs through the application's extractor
and compares features and processing statuses to the frozen training branch. It
does not modify inputs, train models or provide independent scientific validation.

## Completed verification

- All 255 tests passed. One Windows local-HTTP connection-abort occurred in an
  earlier run; the affected group and subsequent complete suite passed without
  changing the HTTP implementation or suppressing the failure.
- The six numeric SVRs matched sklearn on all 352 fitting rows and separate
  probes; maximum export discrepancy was below 2.58e-14 rating points. These
  checks verify arithmetic, not held-out prediction performance.
- The [all-record application audit](../data/derived/ocular_svr_app_validation_v1/validation_summary.json)
  re-imported and processed all 352 original EDFs through the application.
  Every one of the 140 features per trial matched its frozen ocular training
  feature exactly (maximum discrepancy 0), and all processing statuses matched.
- Status counts remained 73 candidate-processed, 261 no-eligible-eye CAR and 18
  guarded CAR fallbacks. No trial was dropped. All 2,404 protected input/model/code
  hashes remained unchanged during validation.
- The running English browser interface displayed six SVR cards and correct
  held-out replay. Real-bundle Streamlit tests matched every displayed SVR
  MAE/RMSE value to the new comparison table exactly, with no UI exceptions.
- A synthetic unknown EDF used the full-data SVR bundle with no actual rating;
  changed timing on a training recording was marked in-sample. Result exports
  preserved preprocessing/model provenance and omitted raw files and waveforms.

These are integration and numerical-parity checks. No additional independent
participants or scientific validation were obtained by integrating the model.
