# Experimental ICA preprocessing

[Project map](PROJECT_MAP.md) | [Preprocessing modules](../tactisense/preprocessing/README.md)

## Status

The [candidate-processing implementation](../tactisense/preprocessing/eeg_ica_cleaning.py)
is separate from the current filter-only analysis and Streamlit application. It
was adapted from the supplied example notebook, not executed unchanged.

Two fixed exploratory profiles processed the same eight recordings from four
evenly spaced sorted participant IDs, using the first trial in each condition.
No questionnaire rating, prediction error or quality score selected these trials.
The pilot is not statistically representative and does not reduce the study
sample: all 352 formal trials remain in the existing active dataset.

The first v1 runs used an **incorrect software gate**: `n_iter_ == max_iter` was
treated as failure. MNE 1.13.2's Infomax also assigns its counter to the maximum
when its weight-change stopping criterion is met. A controlled reproduction
stopped after three logged updates but returned 50 for a cap of 50. The original
seven-of-eight nonconvergence interpretation is therefore invalid, not evidence
of a data-quality problem. The original output files are retained as history.
See the [pinned-version source](https://github.com/mne-tools/mne-python/blob/v1.13.2/mne/preprocessing/infomax_.py).

Corrected v2 runs use observed optimizer stopping state, without changing ICA
settings, the 0.90 candidate thresholds or the 1000-iteration cap:

| Profile | Fitted components | Corrected numerical checks | Experimental removals |
|---|---|---|---|
| Average-reference numerical rank | 13 per recording | 16/16 seed fits met a stopping criterion | One candidate component in each of 3/8 recordings |
| Notebook-style 99% PCA variance | 9-13 per recording | 16/16 seed fits met a stopping criterion | One candidate component in each of 4/8 recordings |

Each profile had 14 weight-change stops and two small-angle stops. The remaining
recordings were CAR-only controls with no agreed eligible component, not proof
that they had no artifacts. The two profiles reuse the same recordings; do not
sum their candidate counts as unique cleaned study trials or treat the proportions
as prediction accuracy. More removals do not establish a better cleaning method.

Independent checks found the v1/v2 unmixing, PCA and whitening arrays exactly
equal for all 32 corresponding seed fits. Only the erroneous eligibility gate
changed. All saved candidate arrays were independently replayed from saved ICA
transforms, within 3.98e-13 microvolts. Protected source/model/output hashes and
unchanged analysis timing were checked.

No channels were interpolated and no trials were excluded. These are still
experimental candidate removals, not independent scientific validation of artifact
identity or neural-signal preservation. No full-352-trial run, feature replacement,
ML evaluation or application promotion has been made.

The subsequent [candidate evidence audit](ICA_CANDIDATE_EVIDENCE.md) assessed
all components, candidate figures and per-band feature changes. It found ocular-
consistent evidence but also ambiguous muscle labels and material feature changes;
it did not establish independent artifact truth or promote the policy.

## Implemented safeguards and adaptations

- Reproduce the original full-record 1-45 Hz filter exactly before cropping to
  the confirmed reference-start/touch-end interval. Do not apply a 100 Hz cutoff
  to 128 Hz data, or switch to the notebook's motor-task 7-30 Hz final band.
- Keep each recording independent. Do not pool people, borrow held-out recordings,
  or use questionnaire ratings to choose components.
- Use average reference and approximate template positions by channel name. MNE
  1.13.2's `colin27_1020` is the replacement name for `standard_1020`; the 14 used
  coordinates were verified identical. They are not measured participant geometry.
- Detect exact-flat runs of at least one second in raw analysis-period samples.
  This is deliberately limited detection, not a replacement for all PyPREP
  flatness/noise/correlation/RANSAC checks. High amplitude is a warning only.
- Fit extended Infomax independently with seeds 42 and 2026. The rank profile
  respects the average-reference rank reduction. The variance profile uses 0.99
  as in the notebook; `ICA.apply` retains the unmodeled PCA residual dimensions.
- Require finite arrays, near-exact no-exclusion reconstruction and an observed
  official Infomax stopping criterion before considering ICLabel outputs. Record
  returned counters as counters, not convergence indicators. The scoped observer
  retains only stopping scalars and restores the trace hook on exit. It refuses
  an existing debugger/coverage trace rather than overwriting it; run this
  experiment normally outside those tools. Unexpected optimizer state fails closed.
- Match sources across seeds. Only matching eye/muscle labels with both scores
  at least 0.90 and absolute source correlation at least 0.90 become candidates.
  Brain, other, heart, line-noise and channel-noise labels are not automatically
  removed. Never claim the scores are artifact truth or emotion confidence.
- A candidate must satisfy fixed component-count and signal-energy safeguards.
  These conservative project rules are not validated scientific thresholds.
- Optional interpolation follows usable ICA and is limited to at most two
  exact-flat channels using template geometry. Failures retain explicit fallback
  statuses, never a claim of successful cleaning.
- Preserve every selected trial audit row, including failures. Never delete a
  source recording or silently evaluate only successful corrections.

ICLabel is outside its recommended preprocessing domain here. Its authors note
that departures from extended Infomax, average reference and 1-100 Hz may impair
classification; 128 Hz recordings cannot supply a true 100 Hz passband.
[Official ICLabel example](https://mne.tools/mne-icalabel/stable/generated/examples/00_iclabel.html)
and [MNE ICA documentation](https://mne.tools/stable/generated/mne.preprocessing.ICA.html).

## Reproduction

The optional [preprocessing requirements](../requirements-preprocessing.txt)
pin the tested ICLabel 0.10.0 and ONNX Runtime 1.32.0 alongside the existing
project requirements. They are not needed to start the existing app. Install
them in the project environment only when running this separate experiment.

From the project root, using a **new empty output directory**:

```powershell
& '.venv/Scripts/python.exe' -m tactisense.preprocessing.eeg_ica_cleaning --scope pilot --profile rank --output data/derived/ica_rank_repeat_v1
& '.venv/Scripts/python.exe' -m tactisense.preprocessing.eeg_ica_cleaning --scope pilot --profile variance99 --output data/derived/ica_variance_repeat_v1
& '.venv/Scripts/python.exe' -m unittest discover -s tests -p test_eeg_ica_cleaning.py -v
```

Existing nonempty output folders are rejected. The optional `--reference-notebook`
argument records the supplied notebook's hash without executing or copying it.
The `--scope all` option is an explicit experiment operation, not a qualified
cleaning recommendation or an automatic promotion to the active dataset.

The current local outputs are
[corrected rank pilot](../data/derived/ica_cleaning_pilot_rank_v2/CLEANING_REPORT.md) and
[corrected 99%-variance pilot](../data/derived/ica_cleaning_pilot_variance99_v2/CLEANING_REPORT.md).
The [first rank run](../data/derived/ica_cleaning_pilot_v1/CLEANING_REPORT.md) and
[first variance run](../data/derived/ica_cleaning_pilot_variance99_v1/CLEANING_REPORT.md)
are superseded for stopping-status interpretation. All outputs are private and
absent from a source-only checkout.

## What the files mean

- `cleaning_plan.json`: frozen parameters, selected IDs, dependencies and protected
  input hashes, written before fitting.
- `trial_audit_private.json`: every selected recording's fits, warnings, unresolved
  reasons and distinction between candidate and actually applied components.
- `components_private.csv`: matched labels/scores for numerically usable pairs.
  Missing rows are not proof of no artifacts; consult trial-level failure statuses.
- `signals/`: filter-only, CAR-only and candidate analysis-interval arrays. Use
  `sample_origin` to locate them in original recording time; these are not full EDFs.
- `transforms/`: saved MNE ICA transforms, including unresolved fits for audit.
- `plots/`: illustrative AF3, mean PSD and all-channel amplitude comparisons.
  Smoother or smaller signals do not establish better recovery of brain activity.
- `cleaning_summary.json`: counts, hashes and no-promotion indicators.

## Next gate

Do not replace existing EEG statistics or app models with these pilot outputs.
A defensible follow-up needs independently justified fitting/cleaning settings
and evidence of artifact identity and neural-signal preservation. Do not lower
the exclusion threshold or pick a preprocessing method merely to improve model
scores. Any eventual ML comparison must include filter-only and CAR-only controls,
retain all trial outcomes/fallbacks, and preserve participant-separated validation.
