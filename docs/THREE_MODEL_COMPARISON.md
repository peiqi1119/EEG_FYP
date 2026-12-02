# Three-model comparison and selection

This experiment answers a different question from the earlier
[three-preprocessing SVR comparison](SVR_PREPROCESSING_COMPARISON.md): which of
Ridge, SVR and random forest performs best on the **same fixed ocular-only EEG
features**? It does not compare different preprocessing pipelines or silently
change the active application.

## Fixed data and evaluation

- All 352 trials from 22 participants, including every guarded CAR fallback.
- All 140 touch-minus-reference EEG predictors; no object identity, participant
  identity, gender, condition metadata or other ratings in the feature matrix.
- The same six original 0-5 questionnaire targets, without rounding or clipping.
- The exact original 22 outer participant-held-out folds and five inner grouped
  folds with shuffle seed 42. Every held-out person stays out of tuning/scaling.
- Original parameter grids: six Ridge, 36 SVR and eight random-forest candidates.
  The forest retains its original 200 trees and fixed seed 42. StandardScaler is
  fitted on training subsets only for Ridge/SVR; the forest remains unscaled.
- Hyperparameters minimise participant-balanced inner out-of-fold MAE. Inner
  failures invalidate the candidate, with no successful-only averages.
- Training-only mean and median predictors remain EEG-free comparison methods.

The previous ocular-only SVR/benchmark results are reused after verifying their
hashes, feature-source identity, trial/target coverage and identical splits.
Ridge and forest are newly fitted. Reusing exactly the same computation is not
an additional independent replication. All source, model and input hashes are
checked again at completion; output folders must be fresh.

## How a model is chosen

The single-family recommendation uses the lowest equal-target mean of the six
participant-balanced outer MAEs. All six targets have the same 0-5 range.
Per-target winners are listed separately. Exact ties use the fixed family order
Ridge, SVR, random forest. No recommendation is produced if any family lacks
complete participant coverage for any target.

Those final rankings use already observed outer results: their displayed errors
are descriptive, not independent validation of choosing that final winner.
The experiment therefore also evaluates a separate **inner-selected policy**:
within each outer fold and target, choose the family with the lowest best inner
MAE, then use only that family's held-out predictions. Outer errors cannot
choose the family. An outer failure of the chosen family remains a failure;
there is no switch to another model after seeing test outcomes.

The best of three EEG models can still be weaker than an EEG-free constant
predictor. Better relative performance does not guarantee reliable prediction,
artifact-free neural signals, calibrated confidence or real-time applicability.
The same cohort and objects have been examined before; this is exploratory,
not a new external test or preregistered confirmatory analysis.

## Implementation and reproduction

- [Comparison runner](../tactisense/ml/eeg_model_comparison.py)
- [Shared evaluator](../tactisense/ml/eeg_ml.py)
- [Family-choice and provenance tests](../tests/test_eeg_model_comparison.py)
- [Private output folder](../data/derived/ocular_three_model_comparison_v1/)

From the project root, choose a fresh output:

```powershell
& '.venv/Scripts/python.exe' -m tactisense.ml.eeg_model_comparison --output data/derived/ocular_three_model_comparison_repeat_v1 --workers 4
& '.venv/Scripts/python.exe' -m unittest discover -s tests -q
```

The report, recommendation, candidate scores, fit-local scaler audit, explicit
splits and all held-out predictions remain private/Git-ignored. A recommendation
does not train a final deployment bundle or update Streamlit, existing statistics
or the active dataset pointer.

## Completed selection

The [private comparison report](../data/derived/ocular_three_model_comparison_v1/MODEL_COMPARISON_REPORT.md)
and [machine-readable recommendation](../data/derived/ocular_three_model_comparison_v1/model_selection.json)
select **SVR** as the single-family recommendation under the fixed primary MAE
rule. These values average the six participant-balanced target errors equally:

| Family | Macro MAE | Macro RMSE |
|---|---:|---:|
| Ridge | 1.3531 | 1.5754 |
| SVR | 1.3309 | 1.5809 |
| Random forest | 1.3421 | 1.5467 |

SVR has lower mean MAE than both other EEG models for fear, stress, relaxation,
pleasantness and comfort. Random forest has the lowest mean MAE for liking
(1.4672 versus SVR 1.5038 and Ridge 1.4758).

The recommendation is metric-specific: forest has the lower macro RMSE, which
weights larger errors more strongly. SVR is not best on every metric. Its macro
MAE advantage is about 0.0112 points over forest and 0.0223 over Ridge on the 0-5
rating scale; this is a small descriptive lead, not a significance claim.
The fixed three-family comparison is limited to the ocular-only branch; it does
not replace the earlier filter-only model ranking used by the current app.

The training-only inner-family policy chose SVR in 98 outer target/person folds
and forest in 34; Ridge was not selected by that policy. All 132 target/person
tasks completed, with no failed base outer models and no invalid candidates.
All 352 trials were retained. No final model was deployed or application changed.

All 247 regression tests passed. Independent refitting of the 396 selected
Ridge/SVR/forest models, direct constant calculations and policy replay exactly
reproduced all 12,672 prediction values. All 6,336 reused SVR/benchmark values
matched their cached source. Independent calculations checked 27,984 training-only
scaler audit positions, 36 performance-summary rows, the final ranking and every
per-target choice. All 2,246 protected hashes and 143 output hashes matched.
These checks establish computational reproduction, not independent scientific
validation of selecting SVR after examining this cohort.
