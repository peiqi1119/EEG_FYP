# Ocular-only comparison

This separate, exploratory experiment follows the
[saved-component evidence audit](ICA_CANDIDATE_EVIDENCE.md). It does not replace
the active dataset, previous analyses, saved prediction bundles or Streamlit.

## Frozen comparison

All 352 trials from 22 participants are processed in three matched branches:

| Branch | Processing |
|---|---|
| Filter only | Original full-record 1-45 Hz filtering |
| CAR only | Same filtering, then average reference over non-flat channels |
| Ocular only | CAR plus eligible eye-blink-labelled ICA candidates; explicit fallbacks |

Timing, trial identities, sample counts and Welch band-feature definitions stay
unchanged. All 420 exported features per trial (140 each for reference, touch and
touch-minus-reference) in the first branch must reproduce the original values
exactly. Prediction targets and model errors are not used for decisions.

The rank profile is fixed in advance: extended Infomax with seeds 42 and 2026.
Both fits must meet the observed optimizer-stopping and reconstruction checks.
Matched sources require absolute correlation >=0.90, the same eye-blink label
and both ICLabel scores >=0.90. The existing component-count and signal-energy
guards remain unchanged. Muscle-labelled components are not eligible, and
interpolation is disabled to isolate ocular processing from channel repair.

Unresolved ICA or no eligible component retains CAR, with an explicit status.
More than two exact-flat channels retains the filter-only signal and is not
called CAR. Input/provenance or feature failures prevent a complete-comparison
claim; they are not silently excluded. All input/code hashes are checked before
and after the run. Nonempty outputs cannot be overwritten or automatically resumed.

## Interpretation

This policy was informed by a pilot from the same cohort. It is not a new
independent validation dataset. ICLabel scores and the numerical safeguards do
not establish artifact truth or guarantee preserved neural activity, especially
given the 1-45 Hz versus recommended 1-100 Hz preprocessing difference.
Feature changes are not prediction accuracy. No new ML evaluation is performed
by this command; no better-prediction claim is warranted from smoother signals.

## Implementation and reproduction

- [Comparison runner](../tactisense/preprocessing/eeg_ocular_comparison.py)
- [Shared ICA implementation](../tactisense/preprocessing/eeg_ica_cleaning.py)
- [Comparison regression tests](../tests/test_eeg_ocular_comparison.py)
- [Private output folder](../data/derived/ocular_only_comparison_v1/)

The optional [preprocessing dependencies](../requirements-preprocessing.txt)
must already be installed. From the project root, choose a fresh output folder:

```powershell
& '.venv/Scripts/python.exe' -m tactisense.preprocessing.eeg_ocular_comparison --output data/derived/ocular_only_comparison_repeat_v1 --workers 4
& '.venv/Scripts/python.exe' -m unittest discover -s tests -q
```

Outputs include the frozen plan, complete trial/component audit, cropped arrays,
ICA transforms, three full feature tables and native-unit change summaries.
Participant-level signals and tables remain private and Git-ignored.

## Completed run

The private [comparison report](../data/derived/ocular_only_comparison_v1/COMPARISON_REPORT.md)
contains all 352 trials in each branch, with 140 features per period and no
excluded trials or interpolated channels:

| Ocular-branch status | Trials |
|---|---:|
| Eye-candidate processing applied | 73 |
| No eye candidate meeting the fixed rule; CAR retained | 261 |
| Candidate exceeded the signal-energy guard; CAR retained | 18 |

Seventy-seven eye-labelled components were removed across the 73 candidate
trials (57 eyes-open, 16 blindfolded). No muscle-labelled component was removed.
All 704 individual seed fits met an observed optimizer stopping criterion:
500 weight-change stops and 204 small-angle stops. Thus the 18 guarded fallbacks
are not optimizer failures. None of the analysis intervals had an exact-flat
channel under the fixed detection rule.

Independent post-run checks verified all 443,520 exported spectral values with
direct SciPy calculations, complete three-branch trial coverage and exact
baseline-feature reproduction. Saved transforms replayed all 73 applied
candidate trials with maximum discrepancy below 4.55e-13 microvolts. All 755
protected input/code hashes and 1,064 output hashes matched. All 231 regression
tests passed, and the dependency check reported no conflicts.

These are computational checks, not biological artifact validation. ML has not
been recomputed. A next performance experiment should compare the same SVR
family, targets, participant-separated nested folds and training-only scaling
across all three complete feature tables, including every fallback. This would
remain an exploratory same-cohort comparison, not external validation.

That subsequent [matched SVR evaluation](SVR_PREPROCESSING_COMPARISON.md) is now
complete in a separate output folder. It found small, mixed prediction changes
and did not replace the active model or alter this preprocessing run.
