# ICA candidate evidence: current findings

[Experiment guide](ICA_PREPROCESSING_EXPERIMENT.md) | [Code map](PROJECT_MAP.md)

## Coverage

The [evidence module](../tactisense/preprocessing/eeg_ica_evidence.py) assessed all
191 fitted components across the same eight pilot recordings and two corrected
profiles. Every one of the 16 trial/profile combinations has an audit row.
Seven component-removal decisions concern four distinct recordings, not seven
independent recordings or participants.

No ICA was refitted, no labels were recalculated and no questionnaire target or
model error was loaded. Exports include seven candidate map/waveform/spectrum
figures, all 4,480 channel/period/band comparison rows, all 4,480 signed
touch-minus-reference feature-change rows and the same-trial profile comparison.
Filter-to-average-reference and average-reference-to-candidate changes are
separated so that reference effects are not mistaken for ICA effects.

## Findings and limits

The two distinct eye-blink-labelled candidates, repeated across the profiles,
have 63-72% of their squared mixing-map weights on the six defined frontal
sensors and approximately 67-83% of source power in 1-4 Hz. The inspected
waveforms/maps are consistent with an ocular interpretation, not independently
confirmed eye-blink truth. Template maps are not brain-source localization.

The muscle-labelled candidates are less uniform. One has about 55% of its
1-45 Hz component power in alpha plus beta. Another, present only in the
variance profile, has about 83% in delta and a pronounced transient. The
automatic label alone does not establish the physiological or recording process.
Alpha/beta content does not prove a component is neural; low-frequency content
does not establish a particular artifact either.

Across candidate-affected pilot recordings and sensors, touch alpha-power
changes range from approximately -61.5% to +115.7%; beta changes range from
-75.3% to +197.2%. These are CAR-to-candidate power changes, not accuracy scores.
They show a material effect on research features, not that brain activity was
necessarily removed or recovered. Inspect absolute levels alongside percentages.

Power can increase after removing a component because mixed signals can have
negative cross-spectral terms. For the largest beta-increase example, candidate
power plus removed-signal power plus their cross term reproduced pre-removal
power. This was numerically verified; an increase is not necessarily a calculation
error, but it is not proof of improved signal quality.

The profiles agree on three affected recordings; the variance profile adds one.
Candidate waveforms differ, with a normalized signal distance of about 0.316 for
the extra-removal case. Neither more removals nor stronger attenuation makes a
profile scientifically preferable.

## Verification is not artifact ground truth

All 223 tests passed, including 13 evidence tests. An independent SciPy
calculation reproduced all 4,480 band-change rows from saved arrays. Complete
component/trial coverage, power-fraction partitions, protected-input hashes and
the spectral identity in the largest beta-increase example were checked.
Retained-IC replay verifies a linear operation, not physiological validity of
the retained or excluded components. ICLabel uses related evidence and is not
an independent reference for this audit.

No independent EOG/EMG reference is available in these exports. This does not
make every EEG-only ICA method unusable or make EOG mandatory; it limits what
these same-data checks establish. Frontal EEG can contain brain activity and
must not silently be treated as pure EOG.
[MNE's frontal-proxy caution](https://mne.tools/stable/auto_tutorials/preprocessing/40_artifact_correction_ica.html#using-a-simulated-channel-to-select-ica-components).

## Current decision and next option

Do not promote the current eye-plus-muscle policy as if artifact identity and
neural preservation had been validated. No candidate was newly accepted or
rejected by this descriptive audit.

A possible next experiment is a separately specified conservative ocular-only
policy, retaining ambiguous muscle-labelled components, compared against both
filter-only and average-reference-only controls. It would be a provisional
research comparison, not artifact-free certification. This option has **not**
been implemented or adopted by this evidence step. Do not choose a policy solely
because it improves prediction scores.

All 352 active study trials, original recordings, existing features,
questionnaire/EEG analyses, prediction models and Streamlit behavior remain
unchanged. No full-dataset cleaning or new ML evaluation was performed.

## Subsequent experiment

The later [ocular-only comparison](OCULAR_ONLY_COMPARISON.md) implements a
separate all-trial candidate branch with filter-only and CAR-only controls.
It does not change this historical evidence audit or adopt a new active policy.

## Local outputs and reproduction

The detailed [evidence report](../data/derived/ica_candidate_evidence_v1/EVIDENCE_REPORT.md)
links the seven figures and complete audit tables. Outputs are private, excluded
from Git and absent from a source-only checkout.

From the project root, use a fresh output folder:

```powershell
& '.venv/Scripts/python.exe' -m tactisense.preprocessing.eeg_ica_evidence --output data/derived/ica_candidate_evidence_repeat_v1
& '.venv/Scripts/python.exe' -m unittest discover -s tests -p test_eeg_ica_evidence.py -v
```

This reads saved corrected pilots only. It does not fit ICA, run ICLabel, retrain
models, change the active dataset or edit recordings. Superseded/missing inputs
and nonempty output folders are rejected.
