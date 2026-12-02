# Matched SVR preprocessing evaluation

This independent experiment evaluates the three frozen branches from the
[ocular-only preprocessing comparison](OCULAR_ONLY_COMPARISON.md). It does not
replace the active analysis or train a final deployment bundle.

## Fixed design

- All 352 trials, 22 participants, six original 0-5 questionnaire targets.
- Three fixed branches: original filter only, CAR only, and CAR plus eligible
  eye-labelled ICA candidates. All 18 guarded CAR fallbacks remain included.
- The same 140 touch-minus-reference EEG features in every branch. Participant
  IDs control splits and joins only; metadata and other ratings never enter X.
- The original 22 outer leave-one-participant-out folds. Every test person is
  absent from training, scaling and parameter selection for that fold.
- The original five inner participant-group folds, shuffled with seed 42.
- The original 36 RBF SVR candidates: C in 0.1/1/10/100, epsilon in 0.1/0.2/0.5,
  and gamma in scale/0.001/0.01, in the original Cartesian-product order.
- StandardScaler is fitted on each inner/outer training subset only. Training
  counts and mean/variance hashes are logged. No feature selection or target scaling.
- Hyperparameters minimise equal-participant inner out-of-fold MAE. Exact ties
  use the first listed candidate. Test errors never select hyperparameters.
- Training-only mean and median dummy regressors provide EEG-free benchmarks.
- Predictions remain continuous, unrounded and unclipped. No trial rejection,
  hidden fallback estimator, revised grid or successful-only performance mean.

The runner freezes hashes and explicit splits before fitting. The split rows
must match the original evaluation, and filter-only features must reproduce the
original predictors exactly. With complete model coverage, all 6,336 original
SVR/mean/median held-out predictions are checked against the previous evaluation.
Every source/preprocessing/model/code checksum is checked again at completion.

## Interpretation

Report participant-balanced MAE/RMSE and defined R2/Spearman counts. An MAE of 1
means an average error of one point on the 0-5 scale. A dummy ignores EEG; an EEG
model should be compared against both dummy strategies, not only other EEG models.
Classification accuracy, precision, recall and F1 do not describe these continuous
regression predictions.

Paired participant error differences are descriptive, not significance tests.
This uses a previously inspected cohort and an ocular policy informed by its
pilot recordings. A lower outer error is not independent validation of a winning
preprocessing branch. No new people, unfamiliar objects, calibrated confidence
or biological artifact ground truth are established by this experiment.

Per-record preprocessing is outcome-blind and does not pool people, but uses the
whole analysis interval. This is offline prediction, not causal real-time EEG
streaming. Better prediction would not establish cleaner neural signals; worse
prediction would not establish that removing artifacts was scientifically wrong.

## Code and local outputs

- [Matched SVR runner](../tactisense/ml/eeg_preprocessing_svr.py)
- [Shared original evaluator](../tactisense/ml/eeg_ml.py)
- [Regression tests](../tests/test_eeg_preprocessing_svr.py)
- [Private comparison folder](../data/derived/preprocessing_svr_comparison_v1/)

From the project root, choose a fresh output folder:

```powershell
& '.venv/Scripts/python.exe' -m tactisense.ml.eeg_preprocessing_svr --output data/derived/preprocessing_svr_comparison_repeat_v1 --workers 4
& '.venv/Scripts/python.exe' -m unittest discover -s tests -q
```

The complete feature, target, split, candidate-score, scaler, failure and prediction
audit remains local and Git-ignored. Streamlit and saved deployment models are
not automatically changed based on the experiment.

## Completed results

All 396 branch/target/participant evaluations completed with zero failed outer
models and zero invalid tuning candidates. Each branch retained all 352 trials.
The private [completed report](../data/derived/preprocessing_svr_comparison_v1/SVR_COMPARISON_REPORT.md)
includes the full audit and paired participant comparisons.

Mean participant MAE, in rating points (lower is better):

| Rating | Filter SVR | CAR SVR | Ocular SVR | Dummy mean | Dummy median |
|---|---:|---:|---:|---:|---:|
| Fear | 1.0774 | 1.0900 | 1.0615 | 1.1234 | 1.2188 |
| Stress | 1.0303 | 1.0452 | 1.0189 | 1.0308 | 1.1818 |
| Relaxation | 1.4709 | 1.4918 | 1.4646 | 1.4905 | 1.4489 |
| Liking | 1.5104 | 1.5100 | 1.5038 | 1.4939 | 1.4716 |
| Pleasantness | 1.3897 | 1.3927 | 1.3943 | 1.4232 | 1.3778 |
| Comfort | 1.5197 | 1.5345 | 1.5421 | 1.5899 | 1.5483 |

Ocular processing has slightly lower mean MAE than the filter-only branch for
four targets, but higher MAE for pleasantness and comfort. Absolute differences
range from approximately 0.0047 to 0.0224 rating points. Relaxation, liking and
pleasantness still do not outperform both constant benchmarks. All six ocular
target summaries have negative median participant R2. The results do not support
a large or universal prediction improvement, robust emotion decoding, or
automatic adoption of a new preprocessing/model policy.

Independent post-run validation refitted all 396 selected SVRs and recalculated
the constant benchmarks, exactly reproducing all 19,008 held-out predictions.
All 71,676 SVR fit-local scaler audits matched training-only means/variances;
54 summary rows and 1,188 paired participant comparisons were independently
recalculated. All 1,838 protected hashes and 406 output hashes matched. The
filter-only branch exactly reproduced all 6,336 corresponding historical
predictions. All 238 regression tests passed; dependency checks passed.

These software checks improve confidence in the calculation, not the strength
of the EEG prediction itself. Streamlit, deployment bundles, the active analysis
pointer and prior RQ1-RQ4 results remain unchanged. No final model was deployed.

A later, separate [three-model comparison](THREE_MODEL_COMPARISON.md) compares
Ridge/SVR/forest on the fixed ocular-only branch and records a model recommendation.
It does not overwrite this historical three-preprocessing SVR experiment.
