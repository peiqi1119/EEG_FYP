"""Post-hoc candidate evidence and signal-impact audit; never certifies clean EEG."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path

import mne
from mne.preprocessing import read_ica
import numpy as np
from scipy.signal import welch

from tactisense.paths import ROOT
from tactisense.ingestion.eeg_audit import EEG_CHANNELS, read_csv, write_csv
from tactisense.features.eeg_features import BANDS, FEATURES, band_features, period_psd
from tactisense.preprocessing.eeg_all_data import sha
from tactisense.preprocessing.eeg_ica_cleaning import load_inputs, make_raw, safe_child


FRONTAL = ('AF3', 'AF4', 'F3', 'F4', 'F7', 'F8')
POSTERIOR = ('P7', 'P8', 'O1', 'O2')
DEFAULT_RUNS = ('ica_cleaning_pilot_rank_v2', 'ica_cleaning_pilot_variance99_v2')
PLAN = dict(status='descriptive_evidence_not_independent_artifact_validation',
            input='The same eight pilot recordings in both corrected ICA profiles',
            all_components=True, all_selected_trials=True, targets_loaded=False,
            features='Original Welch settings, 1-45 Hz, original reference/touch intervals',
            comparisons=['filter_to_car', 'car_to_candidate'],
            frequency_evidence='Component power fractions in the original five bands; no diagnostic cutoff',
            spatial_evidence='Normalized squared mixing-map weights by named sensor groups, not brain localization',
            source_preservation='Linear retained-IC reconstruction check, not proof of preserved neural activity',
            limitations='ICLabel uses related features; these checks are not independent ground truth. No EOG/EMG reference is available.',
            automatic_acceptance=False, scientific_artifact_validation=False,
            refit_ica=False, model_training=False, app_changed=False, excluded_trials=0)


def component_metrics(pattern, source):
    pattern, source = np.asarray(pattern, float), np.asarray(source, float)
    if (pattern.shape != (14,) or source.ndim != 1 or len(source) < 256
            or not np.isfinite(pattern).all() or not np.isfinite(source).all()):
        raise ValueError('Expected finite 14-channel map and component time series')
    weights = pattern**2
    centered = source-source.mean()
    energy = centered**2
    if weights.sum() <= 0 or energy.sum() <= 0:
        raise ValueError('Zero map/source energy cannot be interpreted')
    f, power = welch(source, fs=128, nperseg=256, noverlap=128, detrend='constant')
    band = np.array([np.trapezoid(power[(f >= low) & (f <= high)], f[(f >= low) & (f <= high)])
                     for _, low, high in BANDS])
    if band.sum() <= 0:
        raise ValueError('Zero component 1-45 Hz power')
    frontal = [list(EEG_CHANNELS).index(n) for n in FRONTAL]
    posterior = [list(EEG_CHANNELS).index(n) for n in POSTERIOR]
    count = max(1, int(np.ceil(len(source)*.05)))
    peak_mask = (f >= 1) & (f <= 45)
    result = dict(frontal_map_energy_fraction=float(weights[frontal].sum()/weights.sum()),
                  posterior_map_energy_fraction=float(weights[posterior].sum()/weights.sum()),
                  frontal_sensor_count=len(frontal), posterior_sensor_count=len(posterior),
                  top_5pct_samples_source_energy_fraction=float(np.sort(energy)[-count:].sum()/energy.sum()),
                  dominant_frequency_hz=float(f[peak_mask][np.argmax(power[peak_mask])]))
    result.update({f'{name}_source_power_fraction': float(value/band.sum())
                   for (name, _, _), value in zip(BANDS, band)})
    return result


def period_features(data, touch_sample):
    data = np.asarray(data, float)
    if (data.ndim != 2 or data.shape[0] != 14 or not np.isfinite(data).all()
            or type(touch_sample) is not int or touch_sample < 384 or data.shape[1]-touch_sample < 768):
        raise ValueError('Invalid analysis-interval data or relative touch boundary')
    output = {}
    for name, bounds in (('reference', [0, touch_sample]), ('touch', [touch_sample, data.shape[1]])):
        f, density, _ = period_psd(data, [bounds])
        output[name] = band_features(f, density).reshape(14, 5, 2)
    return output


def feature_changes(before, after):
    rows, delta_rows = [], []
    for period in ('reference', 'touch'):
        a, b = np.asarray(before[period]), np.asarray(after[period])
        if a.shape != (14, 5, 2) or a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('Invalid feature array')
        for ci, channel in enumerate(EEG_CHANNELS):
            for bi, (band, _, _) in enumerate(BANDS):
                absolute_before, relative_before = map(float, a[ci, bi])
                absolute_after, relative_after = map(float, b[ci, bi])
                if min(absolute_before, absolute_after) < 0:
                    raise ValueError('Power cannot be negative')
                rows.append(dict(period=period, channel=channel, band=band,
                    absolute_before_uv2=absolute_before, absolute_after_uv2=absolute_after,
                    absolute_change_uv2=absolute_after-absolute_before,
                    absolute_percent_change=(100*(absolute_after/absolute_before-1) if absolute_before > 0 else None),
                    relative_before=relative_before, relative_after=relative_after,
                    relative_percentage_point_change=100*(relative_after-relative_before)))
    delta_before = (before['touch']-before['reference']).reshape(-1)
    delta_after = (after['touch']-after['reference']).reshape(-1)
    for name, a, b in zip(FEATURES, delta_before, delta_after):
        # Signed touch-minus-reference values can cross zero; do not divide by them.
        delta_rows.append(dict(feature=name, delta_before=float(a), delta_after=float(b),
                               delta_change=float(b-a), units='uV squared' if name.endswith('_absolute') else 'fraction'))
    return rows, delta_rows


def profile_difference(reference, left, right):
    reference, left, right = (np.asarray(v, float) for v in (reference, left, right))
    if (reference.ndim != 2 or reference.shape != left.shape or left.shape != right.shape
            or not all(np.isfinite(v).all() for v in (reference, left, right))):
        raise ValueError('Profile comparison arrays differ')
    centered = reference-reference.mean(axis=1, keepdims=True)
    denominator = float(np.sum(centered**2))
    if denominator <= 0:
        raise ValueError('No reference energy')
    return float(np.sqrt(np.sum((left-right)**2)/denominator))


def verify_run(root, folder):
    summary_path = folder/'cleaning_summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    if summary.get('gate_version') != 'observed_optimizer_state_v2' or summary.get('scope') != 'pilot':
        raise ValueError('Only corrected pilot runs are supported by this evidence audit')
    for relative, digest in summary['output_sha256'].items():
        if sha(safe_child(folder, relative)) != digest:
            raise ValueError('Source experiment output checksum mismatch')
    plan = json.loads((folder/'cleaning_plan.json').read_text(encoding='utf-8'))
    for relative, digest in plan['protected_inputs_sha256'].items():
        if sha(safe_child(root, relative)) != digest:
            raise ValueError('Protected study input changed')
    audit_rows = json.loads((folder/'trial_audit_private.json').read_text(encoding='utf-8'))
    ids = {r['trial_id'] for r in audit_rows}
    if len(audit_rows) != 8 or len(ids) != 8 or ids != set(plan['selected_trial_ids']):
        raise ValueError('Expected complete eight-trial pilot coverage')
    labels = read_csv(folder/'components_private.csv')
    keys = [(r['trial_id'], int(r['component'])) for r in labels]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate component labels')
    return summary['profile'], audit_rows, {k: r for k, r in zip(keys, labels)}, plan


def trial_evidence(folder, audit, labels):
    identifier = audit['trial_id']
    if audit['status'] not in ('car_only_no_agreed_artifact', 'ica_candidate_experimental'):
        raise ValueError('Trial is unresolved; do not omit it or count it as validated')
    if audit['bad_channels'] or audit['interpolated_channels']:
        raise ValueError('This pilot audit does not validate interpolated-channel effects')
    path = safe_child(folder/'signals', identifier+'.npz')
    with np.load(path, allow_pickle=False) as z:
        if z['channel_names'].tolist() != list(EEG_CHANNELS) or int(z['sample_rate_hz']) != 128:
            raise ValueError('Channel order/sample rate changed')
        arrays = {name: z[name].copy() for name in ('filtered_uv', 'referenced_uv', 'candidate_uv')}
        a, b, c = (int(z[k]) for k in ('reference_start_sample', 'touch_start_sample', 'touch_end_sample'))
        if (int(z['sample_origin']) != a or arrays['filtered_uv'].shape != (14, c-a)
                or any(int(audit[k]) != value for k, value in zip(
                    ('reference_start_sample', 'touch_start_sample', 'touch_end_sample'), (a, b, c)))):
            raise ValueError('Source sample origin/timing changed')
    raw = make_raw(arrays['filtered_uv'])
    raw.set_eeg_reference('average', projection=False, verbose='ERROR')
    np.testing.assert_allclose(raw.get_data()*1e6, arrays['referenced_uv'], rtol=1e-12, atol=1e-10)
    fit = read_ica(safe_child(folder/'transforms', f'{identifier}_42-ica.fif'), verbose='ERROR')
    selected = audit['applied_components']
    if (any(type(i) is not int or not 0 <= i < fit.n_components_ for i in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError('Invalid applied component indices')
    reconstructed = fit.apply(raw.copy(), exclude=selected, verbose='ERROR')
    np.testing.assert_allclose(reconstructed.get_data()*1e6, arrays['candidate_uv'], rtol=1e-12, atol=1e-10)
    before_source = fit.get_sources(raw).get_data()
    after_source = fit.get_sources(reconstructed).get_data()
    retained = [i for i in range(fit.n_components_) if i not in selected]
    scale = np.std(before_source, axis=1)
    if np.any(scale <= 0):
        raise ValueError('Constant ICA source')
    errors = np.max(np.abs(after_source-before_source), axis=1)/scale
    retained_error = float(errors[retained].max()) if retained else None
    removed_ratio = float(np.max(np.std(after_source[selected], axis=1)/scale[selected])) if selected else None
    if retained_error is None or retained_error > 1e-8 or (removed_ratio is not None and removed_ratio > 1e-8):
        raise ValueError('ICA projection replay/retained-source numerical check failed')
    maps = fit.get_components()
    components = []
    for i in range(fit.n_components_):
        label = labels.get((identifier, i))
        if label is None:
            raise ValueError('Missing component label row')
        row = dict(component=i, actually_removed=i in selected, label_seed_42=label['label_seed_42'],
                   score_seed_42=float(label['score_seed_42']), label_seed_2026=label['label_seed_2026'],
                   score_seed_2026=float(label['score_seed_2026']),
                   matched_absolute_correlation=float(label['matched_absolute_correlation']),
                   **component_metrics(maps[:, i], before_source[i]))
        components.append(row)
    stages = {name: period_features(values, b-a) for name, values in arrays.items()}
    powers, deltas = [], []
    for comparison, left, right in (('filter_to_car', 'filtered_uv', 'referenced_uv'),
                                     ('car_to_candidate', 'referenced_uv', 'candidate_uv')):
        p, d = feature_changes(stages[left], stages[right])
        powers.extend(dict(comparison=comparison, **r) for r in p)
        deltas.extend(dict(comparison=comparison, **r) for r in d)
    return dict(arrays=arrays, components=components, powers=powers, deltas=deltas,
                fit=fit, raw=raw, sources=before_source, sample_origin=a, touch_sample=b,
                retained_source_max_error_in_source_sd=retained_error,
                excluded_source_max_remaining_sd_ratio=removed_ratio)


def component_plot(result, component, power_rows, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    i = component['component']
    source = result['sources'][i]
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    pattern = result['fit'].get_components()[:, i]
    pattern = pattern/np.max(np.abs(pattern))
    mne.viz.plot_topomap(pattern, result['raw'].info, names=list(EEG_CHANNELS),
                        axes=axes[0, 0], show=False, cmap='RdBu_r', vlim=(-1, 1))
    axes[0, 0].set_title('Template sensor map; arbitrary polarity\nNot brain-source localization')
    times = (np.arange(len(source))+result['sample_origin'])/128
    axes[0, 1].plot(times, source, lw=.6, color='#6366f1')
    axes[0, 1].axvline(result['touch_sample']/128, color='#f59e0b', ls='--')
    axes[0, 1].set(xlabel='Original recording time (s)', ylabel='ICA source (arbitrary units)', title='Source waveform; dashed line: touch')
    f, power = welch(source, fs=128, nperseg=256, noverlap=128)
    axes[1, 0].semilogy(f, np.maximum(power, np.finfo(float).tiny), color='#14b8a6')
    axes[1, 0].set(xlim=(1, 45), xlabel='Hz', ylabel='Source PSD (arbitrary units)', title='Component spectrum, not independent EOG/EMG')
    heat = np.array([[next(r['absolute_percent_change'] for r in power_rows
                          if r['comparison'] == 'car_to_candidate' and r['period'] == 'touch'
                          and r['channel'] == channel and r['band'] == band)
                     for band, _, _ in BANDS] for channel in EEG_CHANNELS], dtype=float)
    scale = max(1., float(np.nanmax(np.abs(heat))))
    shown = axes[1, 1].imshow(heat, aspect='auto', cmap='RdBu_r', vmin=-scale, vmax=scale)
    axes[1, 1].set(xticks=range(5), xticklabels=[b[0] for b in BANDS],
                   yticks=range(14), yticklabels=EEG_CHANNELS, title='Touch power change: CAR to candidate (%)')
    figure.colorbar(shown, ax=axes[1, 1], shrink=.8)
    figure.suptitle(f"Candidate IC {i}: ICLabel '{component['label_seed_42']}' (unverified)\nSame-data evidence; not proof that neural activity is preserved")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def run(root, output, run_names=DEFAULT_RUNS):
    root, output = Path(root).resolve(), Path(output).resolve()
    derived = root/'data/derived'
    if output.parent != derived or (output.exists() and any(output.iterdir())):
        raise ValueError('Use a new empty direct child of data/derived; no overwrite')
    if len(run_names) != 2 or len(set(run_names)) != 2:
        raise ValueError('Compare exactly two distinct corrected pilot runs')
    source_rows, _, protected = load_inputs(root)
    protected.extend([Path(__file__), root/'tactisense/features/eeg_features.py',
                      root/'tactisense/preprocessing/eeg_ica_cleaning.py'])
    source_lookup = {r['trial_id']: r for r in source_rows}
    inputs = []
    for name in run_names:
        folder = safe_child(derived, name)
        profile, audits, labels, plan = verify_run(root, folder)
        inputs.append((folder, profile, audits, labels))
        protected.extend(p for p in folder.rglob('*') if p.is_file())
        protected.extend(safe_child(root, p) for p in plan['protected_inputs_sha256'])
    if {p for _, p, _, _ in inputs} != {'rank', 'variance99'}:
        raise ValueError('Expected rank and variance99 profiles')
    if {r['trial_id'] for r in inputs[0][2]} != {r['trial_id'] for r in inputs[1][2]}:
        raise ValueError('Profiles must cover the same pilot trials')
    before = {str(p.relative_to(root)): sha(p) for p in set(protected)}
    output.mkdir(parents=True, exist_ok=True)
    (output/'plots').mkdir()
    frozen = dict(PLAN, created_utc=datetime.now(timezone.utc).isoformat(),
                  source_runs=list(run_names), code_sha256=sha(Path(__file__)),
                  software={p: importlib.metadata.version(p) for p in ('mne', 'numpy', 'scipy')},
                  protected_input_sha256=before)
    (output/'evidence_plan.json').write_text(json.dumps(frozen, indent=2)+'\n', encoding='utf-8')
    components, powers, deltas, trial_rows, profile_arrays = [], [], [], [], {}
    for folder, profile, audits, labels in inputs:
        for audit in audits:
            identifier = audit['trial_id']
            prefix = dict(profile=profile, trial_id=identifier)
            try:
                original = source_lookup[identifier]
                for key in ('source_sha256', 'reference_start_sample', 'touch_start_sample', 'touch_end_sample'):
                    if str(audit[key]) != str(original[key]):
                        raise ValueError('Evidence input differs from original frozen source/timing')
                result = trial_evidence(folder, audit, labels)
                local_components = [dict(**prefix, **r) for r in result['components']]
                for row in result['components']:
                    if row['actually_removed']:
                        component_plot(result, row, result['powers'], output/'plots'/f'{profile}_{identifier}_IC{row["component"]:02d}.png')
                components.extend(local_components)
                powers.extend(dict(**prefix, **r) for r in result['powers'])
                deltas.extend(dict(**prefix, **r) for r in result['deltas'])
                profile_arrays[(profile, identifier)] = result['arrays']
                status = dict(status='evidence_computed_not_validated',
                              applied_components=audit['applied_components'], reason='',
                              retained_source_max_error_in_source_sd=result['retained_source_max_error_in_source_sd'],
                              excluded_source_max_remaining_sd_ratio=result['excluded_source_max_remaining_sd_ratio'])
            except Exception as error:
                status = dict(status='unresolved_evidence_failure', applied_components=audit['applied_components'],
                              reason=f'{type(error).__name__}: {error}')
            trial_rows.append(dict(**prefix, **status))
            print(f"Evidence {profile} | {identifier} | {status['status']}", flush=True)
    comparisons = []
    for identifier in sorted({r['trial_id'] for r in inputs[0][2]}):
        left, right = (profile_arrays.get((p, identifier)) for p in ('rank', 'variance99'))
        if left is None or right is None:
            comparisons.append(dict(trial_id=identifier, status='unresolved', normalized_candidate_difference=None))
            continue
        np.testing.assert_array_equal(left['filtered_uv'], right['filtered_uv'])
        np.testing.assert_array_equal(left['referenced_uv'], right['referenced_uv'])
        comparisons.append(dict(trial_id=identifier, status='computed_not_validated',
            normalized_candidate_difference=profile_difference(left['referenced_uv'], left['candidate_uv'], right['candidate_uv'])))
    exports = [('component_evidence_private.csv', components), ('band_changes_private.csv', powers),
               ('delta_feature_changes_private.csv', deltas), ('trial_evidence_private.csv', trial_rows),
               ('profile_comparison_private.csv', comparisons)]
    for name, rows in exports:
        fields = list(dict.fromkeys(k for row in rows for k in row)) if rows else ['status']
        write_csv(output/name, rows, fields)
    selected = [r for r in components if r['actually_removed']]
    summary = dict(status='evidence_complete_not_independent_artifact_validation',
                   expected_trial_profile_rows=16, trial_profile_rows=len(trial_rows),
                   evidence_status_counts=dict(Counter(r['status'] for r in trial_rows)),
                   all_components_assessed=len(components), removed_component_evidence_rows=len(selected),
                   distinct_trials_with_removal=len({r['trial_id'] for r in selected}),
                   targets_loaded=False, ica_refitted=False, model_trained=False, app_changed=False,
                   scientific_artifact_validation=False, neural_signal_preservation_proven=False,
                   independent_eog_emg_reference=False, excluded_trials=0,
                   protected_inputs_unchanged=before == {str(p.relative_to(root)): sha(p) for p in set(protected)})
    if not summary['protected_inputs_unchanged']:
        raise ValueError('Protected input changed during evidence generation')
    (output/'evidence_summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    report = ['# ICA candidate evidence and signal-impact audit', '',
              '**Descriptive same-data evidence, not independently validated artifact labels or neural-signal preservation.**', '',
              f"Trial/profile audit rows: {len(trial_rows)}/16. Statuses: {summary['evidence_status_counts']}.",
              f"All component rows: {len(components)}. Removed-component evidence rows: {len(selected)} across two profiles, not unique clean trials.", '',
              '## Removed candidates', '',
              '| Profile | Trial | IC | Unverified label | Frontal map energy | Delta source power | Alpha+beta source power |',
              '|---|---|---|---|---|---|---|']
    for row in selected:
        plot = f"plots/{row['profile']}_{row['trial_id']}_IC{row['component']:02d}.png"
        report.append(f"| {row['profile']} | [{row['trial_id']}]({plot}) | {row['component']} | {row['label_seed_42']} | {100*row['frontal_map_energy_fraction']:.1f}% | {100*row['delta_source_power_fraction']:.1f}% | {100*(row['alpha_source_power_fraction']+row['beta_source_power_fraction']):.1f}% |")
    report += ['', 'Frontal energy uses six of 14 sensors (AF3/AF4/F3/F4/F7/F8); it is not a probability or localized brain-source estimate. Template maps have arbitrary scale and polarity.', '',
               '## Signal changes', '',
               'Filter-to-CAR and CAR-to-candidate changes are exported separately for every channel, band and reference/touch period. This separates reference effects from ICA effects.',
               'Absolute band-power percentages use a positive baseline; zero baselines remain undefined. Relative-power changes are percentage points. Signed touch-minus-reference changes use native units, never division by a possibly zero/negative baseline.',
               'Large percentage changes can arise from small original band power; inspect the exported absolute values, not percentages alone.',
               'Retained-IC replay checks are linear algebra checks and do not show that the retained ICs are exclusively neural or that excluded ICs contain no neural activity.', '',
               '## Limits and decision', '',
               'Component spectra, sensor maps, same-data repeatability and ICLabel scores are related evidence, not independent ground truth. Eye/muscle labels remain unverified. Frontal EEG must not be treated as pure EOG.',
               'No acceptance threshold was fitted to these diagnostics. More removal or lower power is not automatically better. Do not select a profile from these counts or from improved prediction scores.',
               'The method still needs defensible artifact-identity and neural-preservation evidence before full-dataset promotion. No full-dataset preprocessing, feature replacement, statistical rerun or model retraining occurred.', '',
               '## Exports', '', '- [Summary](evidence_summary.json)', '- [Frozen descriptive plan](evidence_plan.json)',
               '- [All component evidence](component_evidence_private.csv)', '- [Every trial/profile status](trial_evidence_private.csv)',
               '- [Per-channel/period/band changes](band_changes_private.csv)', '- [Signed delta-feature changes](delta_feature_changes_private.csv)',
               '- [Same-trial profile comparison](profile_comparison_private.csv)', '',
               '[MNE ICA guidance and frontal-proxy caution](https://mne.tools/stable/auto_tutorials/preprocessing/40_artifact_correction_ica.html#using-a-simulated-channel-to-select-ica-components).', '',
               'Private coded research evidence; do not publish participant-level plots or tables without authorization.']
    (output/'EVIDENCE_REPORT.md').write_text('\n'.join(report)+'\n', encoding='utf-8')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--runs', nargs=2, default=DEFAULT_RUNS)
    args = parser.parse_args(argv)
    run(args.root, args.output, args.runs)


if __name__ == '__main__':
    main()
