"""Separate, outcome-blind Infomax/ICLabel experiment; never promotes app models."""

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import importlib.metadata
import inspect
import json
from pathlib import Path
import sys
import warnings

import mne
from mne.preprocessing import ICA
import numpy as np
from threadpoolctl import threadpool_limits

from tactisense.paths import ROOT
from tactisense.ingestion.eeg_audit import EEG_CHANNELS, read_csv, write_csv
from tactisense.preprocessing.eeg_all_data import sha
from tactisense.preprocessing.eeg_pilot import filter_recording
from tactisense.preprocessing.eeg_quality import load_trial, longest_constant_run
from tactisense.preprocessing.eeg_ica_stability import match_components


FS = 128
LABELS = ('brain', 'muscle artifact', 'eye blink', 'heart beat',
          'line noise', 'channel noise', 'other')
PLAN = dict(
    status='experimental_candidates_not_validated_artifact_correction',
    gate_version='observed_optimizer_state_v2',
    sample_rate_hz=128, filter_hz=[1, 45],
    filtering='Reuse and independently reproduce the existing full-record filter before cropping',
    fit_interval='Contiguous confirmed reference-start through touch-end, independently per recording',
    pooling='No pooling of recordings, people, conditions or questionnaire outcomes',
    montage='colin27_1020 (standard_1020 alias) template positions by channel name, not measured coordinates',
    reference='Average of non-flat channels, then re-average all channels after any interpolation',
    bad_channel_rule='At least one exact constant run of 128 samples in raw analysis interval',
    bad_channel_limit=2, amplitude_flags_only_uv=150,
    bad_channel_limits='No PyPREP equivalence claimed; amplitude alone does not mark a bad channel',
    interpolation='MNE spherical splines, after ICA, template geometry; at most two exact-flat channels',
    method='infomax', extended=True, seeds=[42, 2026], max_iter=1000,
    components='Centered numerical rank of good-channel CAR data; at most good-channel count minus one',
    numerical_checks='Finite arrays, observed official Infomax stopping criterion and all-component reconstruction check',
    termination_check='Scoped observation of Infomax return-frame scalars; n_iter_ alone is not a convergence flag in MNE 1.13.2',
    label_backend='onnx', label_threshold=0.90, matched_source_correlation=0.90,
    removable_labels=['eye blink', 'muscle artifact'],
    removal_rule='Both seeds must support the same removable label above threshold on matched sources',
    removal_count_limit='At most floor(n_components / 4); otherwise keep CAR-only fallback',
    removal_energy_limit=0.50, final_energy_ratio_bounds=[0.25, 1.25],
    safety_limits='Exploratory project safeguards, not published artifact-validity thresholds',
    iclabel_domain_warning='1-45 Hz at 128 Hz differs from ICLabel training specifications (1-100 Hz)',
    iclabel_probability_warning='Model scores are not calibrated artifact truth or emotion-prediction confidence',
    pilot_selection='Four evenly spaced sorted participant IDs, first trial in each condition; no quality or targets',
    failures='Keep a trial audit row; never drop a trial or call a fallback artifact-free',
    output='Analysis-interval arrays with explicit original sample origin and unchanged timing',
    excluded_trials=0, targets_loaded=False, model_training=False, app_changed=False,
    scientific_artifact_validation=False,
)


def check_arrays(raw_uv, filtered_uv, bounds):
    raw_uv, filtered_uv = np.asarray(raw_uv, float), np.asarray(filtered_uv, float)
    if raw_uv.ndim != 2 or raw_uv.shape != filtered_uv.shape or raw_uv.shape[0] != 14:
        raise ValueError('Expected equal 14-channel raw/filtered arrays')
    if not np.isfinite(raw_uv).all() or not np.isfinite(filtered_uv).all():
        raise ValueError('Nonfinite source samples; no imputation')
    if len(bounds) != 3 or any(type(v) is not int for v in bounds):
        raise ValueError('Timing must use three integer sample indices')
    a, b, c = bounds
    if not 0 <= a < b < c <= raw_uv.shape[1] or b-a < 3*FS or c-b < 6*FS:
        raise ValueError('Invalid confirmed analysis bounds')
    return raw_uv, filtered_uv


def make_raw(filtered_uv):
    """The supplied data are already filtered; metadata describes that actual filter."""
    info = mne.create_info(list(EEG_CHANNELS), FS, ch_types='eeg')
    info = mne.Info(dict(info, highpass=1.0, lowpass=45.0))
    raw = mne.io.RawArray(np.asarray(filtered_uv, float)*1e-6, info, verbose='ERROR')
    raw.set_montage(mne.channels.make_standard_montage('colin27_1020'), on_missing='raise')
    return raw


def probabilities(values, components):
    values = np.asarray(values, float)
    if (values.shape != (components, 7) or not np.isfinite(values).all()
            or np.any(values < 0) or np.any(values > 1)
            or not np.allclose(values.sum(axis=1), 1, atol=1e-5, rtol=1e-5)):
        raise ValueError('Invalid ICLabel probability matrix')
    return values


def label_fit(raw, ica):
    # Optional import: ordinary app use and synthetic tests need no ICLabel runtime.
    from mne_icalabel.iclabel import iclabel_label_components
    return iclabel_label_components(raw, ica, inplace=False, backend='onnx')


def infomax_termination(values):
    """Interpret observed optimizer state, not MNE's overloaded returned counter."""
    required = {'step', 'change', 'w_change', 'count_small_angle', 'n_small_angle'}
    if not required <= set(values):
        raise ValueError('Infomax stopping state unavailable; do not infer from n_iter_')
    change, threshold = float(values['change']), float(values['w_change'])
    small_limit = values['n_small_angle']
    finite = bool(np.isfinite(change) and np.isfinite(threshold))
    weight_stop = finite and int(values['step']) > 2 and change < threshold
    angle_stop = small_limit is not None and int(values['count_small_angle']) > int(small_limit)
    reason = ('weight_change_threshold' if weight_stop else
              'small_angle_criterion' if angle_stop and finite else 'iteration_limit_or_unresolved')
    return dict(reason=reason, criterion_met=bool(finite and (weight_stop or angle_stop)),
                final_weight_change=change, weight_change_threshold=threshold,
                consecutive_small_angles=int(values['count_small_angle']),
                small_angle_limit=None if small_limit is None else int(small_limit),
                reported_counter=int(values['step']),
                counter_is_convergence_indicator=False)


@contextmanager
def observe_infomax_termination():
    """Observe the installed MNE optimizer without changing its code or stopping rules.

    Only the target function's return event is inspected. No waveform, frame or
    weights are retained. Run outside a debugger/coverage trace: existing trace
    hooks are never overwritten. Unexpected optimizer state fails closed.
    """
    previous = sys.gettrace()
    if previous is not None:
        raise RuntimeError('Run the ICA experiment outside an active debugger/coverage trace')
    code = inspect.unwrap(mne.preprocessing.infomax).__code__
    observations = []

    def returned(frame, event, value):
        if event == 'return' and value is not None:
            observations.append(infomax_termination(frame.f_locals))
        return returned

    def called(frame, event, value):
        if event == 'call' and frame.f_code is code:
            frame.f_trace_lines = False
            frame.f_trace_opcodes = False
            return returned
        return None

    try:
        sys.settrace(called)
        yield observations
    finally:
        sys.settrace(previous)


def fit_infomax(raw, components, seed, labeler=None, max_iter=1000, w_change=1e-12):
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
        warnings.simplefilter('always')
        ica = ICA(n_components=components, method='infomax', random_state=seed,
                  fit_params=dict(extended=True, w_change=w_change), max_iter=max_iter, verbose='ERROR')
        with observe_infomax_termination() as stopping:
            ica.fit(raw, reject=None, flat=None, reject_by_annotation=False, verbose='ERROR')
        if len(stopping) != 1:
            raise ValueError('Expected one observed official Infomax termination')
        source = ica.get_sources(raw).get_data().T
        good = [name for name in raw.ch_names if name not in raw.info['bads']]
        original = raw.get_data(picks=good)
        reconstructed = ica.apply(raw.copy(), exclude=[], verbose='ERROR').get_data(picks=good)
        error = float(np.max(np.abs(original-reconstructed))*1e6)
        scale = max(float(np.max(np.abs(original))*1e6), 1.0)
        if not np.isfinite(source).all() or not np.isfinite(reconstructed).all():
            raise ValueError('Nonfinite ICA source or reconstruction')
        if error > scale*1e-8:
            raise ValueError('ICA all-component reconstruction check failed')
        usable = stopping[0]['criterion_met']
        scores = probabilities((labeler or label_fit)(raw, ica), int(ica.n_components_)) if usable else None
    audit = dict(seed=seed, iterations=int(ica.n_iter_), components=int(ica.n_components_), numerical_checks_passed=usable,
                 termination=stopping[0],
                 reconstruction_max_abs_uv=error,
                 warnings=[str(w.message) for w in caught])
    return dict(ica=ica, sources=source, scores=scores, audit=audit)


def agree_components(left, right, correlation, threshold=.90, minimum_correlation=.90,
                     removable_labels=None):
    """Only matched, repeatable, high-score eye/muscle labels become candidates."""
    removable_labels = tuple(PLAN['removable_labels'] if removable_labels is None else removable_labels)
    if not removable_labels or not set(removable_labels) <= {'eye blink', 'muscle artifact'}:
        raise ValueError('Unsupported removable-label policy')
    n = len(left)
    left, right = probabilities(left, n), probabilities(right, n)
    correlation = np.asarray(correlation, float)
    if (correlation.shape != (n,) or not np.isfinite(correlation).all()
            or np.any(correlation < 0) or np.any(correlation > 1)
            or not 0 < threshold <= 1 or not 0 < minimum_correlation <= 1):
        raise ValueError('Invalid matching correlations or thresholds')
    a, b = left.argmax(axis=1), right.argmax(axis=1)
    selected = []
    rows = []
    for i in range(n):
        eligible = bool(a[i] == b[i] and LABELS[a[i]] in removable_labels
                        and left[i, a[i]] >= threshold and right[i, b[i]] >= threshold
                        and correlation[i] >= minimum_correlation)
        if eligible:
            selected.append(i)
        rows.append(dict(component=i, label_seed_42=LABELS[a[i]], score_seed_42=float(left[i, a[i]]),
                         label_seed_2026=LABELS[b[i]], score_seed_2026=float(right[i, b[i]]),
                         matched_absolute_correlation=float(correlation[i]), removal_candidate=eligible))
    return selected, rows


def energy_check(before, after):
    if before.shape != after.shape or not np.isfinite(after).all():
        raise ValueError('Invalid candidate reconstruction')
    center = lambda x: x-x.mean(axis=1, keepdims=True)
    denominator = float(np.sum(center(before)**2))
    if denominator <= 0:
        raise ValueError('No centered input energy')
    removed = float(np.sum(center(before-after)**2)/denominator)
    ratio = float(np.sum(center(after)**2)/denominator)
    usable = removed <= PLAN['removal_energy_limit'] and PLAN['final_energy_ratio_bounds'][0] <= ratio <= PLAN['final_energy_ratio_bounds'][1]
    return dict(removed_signal_energy_fraction=removed, remaining_energy_ratio=ratio, numerical_guard_passed=bool(usable))


def clean_trial(raw_uv, filtered_uv, bounds, labeler=None, fitter=None, profile='rank',
                removable_labels=None, interpolate=True):
    if profile not in ('rank', 'variance99'):
        raise ValueError('Unknown fixed ICA profile')
    removable_labels = tuple(PLAN['removable_labels'] if removable_labels is None else removable_labels)
    if not removable_labels or not set(removable_labels) <= {'eye blink', 'muscle artifact'}:
        raise ValueError('Unsupported removable-label policy')
    raw_uv, filtered_uv = check_arrays(raw_uv, filtered_uv, bounds)
    a, b, c = bounds
    original = raw_uv[:, a:c]
    filtered = filtered_uv[:, a:c].copy()
    bads = [name for name, values in zip(EEG_CHANNELS, original)
            if longest_constant_run(values) >= FS]
    raw = make_raw(filtered)
    raw.info['bads'] = bads
    audit = dict(status='unprocessed', bad_channels=bads, interpolated_channels=[],
                 amplitude_flag_channels=[name for name, values in zip(EEG_CHANNELS, filtered)
                                          if np.ptp(values) > PLAN['amplitude_flags_only_uv']],
                 sample_origin=a, reference_start_sample=a, touch_start_sample=b, touch_end_sample=c,
                 sample_count=c-a, fitted_rank=0, profile=profile, fitted_components=0,
                 fits=[], candidate_components=[], applied_components=[],
                 reason='', removable_labels=list(removable_labels),
                 interpolation_enabled=bool(interpolate), scientific_artifact_validation=False)
    # Too many failed channels cannot support a trusted reference or ICA fit.
    if len(bads) > PLAN['bad_channel_limit']:
        audit.update(status='filter_only_unresolved', reason='More than two exact-flat channels; no reference/ICA/interpolation applied')
        return dict(filtered_uv=filtered, referenced_uv=filtered.copy(), candidate_uv=filtered.copy(), audit=audit, components=[], fits=[])
    raw.set_eeg_reference('average', projection=False, verbose='ERROR')
    referenced = raw.get_data()*1e6
    good = [name for name in raw.ch_names if name not in bads]
    data = raw.get_data(picks=good)
    rank = min(int(np.linalg.matrix_rank(data-data.mean(axis=1, keepdims=True))), len(good)-1)
    audit['fitted_rank'] = rank
    fits, component_rows = [], []
    candidate = raw.copy()
    status = 'car_only_unresolved'
    try:
        if rank < 2:
            raise ValueError('Insufficient centered rank for ICA')
        components = rank if profile == 'rank' else .99
        for seed in PLAN['seeds']:
            result = (fitter or fit_infomax)(raw.copy(), components, seed, labeler=labeler)
            fits.append(result)
            audit['fits'].append(result['audit'])
        if not all(f['audit']['numerical_checks_passed'] for f in fits):
            raise ValueError('ICA stopping criterion was not established; iteration limit or unresolved state')
        columns, correlation = match_components(fits[0]['sources'], fits[1]['sources'])
        audit['fitted_components'] = fits[0]['sources'].shape[1]
        selected, component_rows = agree_components(fits[0]['scores'], fits[1]['scores'][columns], correlation,
                                                    removable_labels=removable_labels)
        for row, match in zip(component_rows, columns):
            row['matched_component_seed_2026'] = int(match)
        audit['candidate_components'] = selected
        if len(selected) > audit['fitted_components']//4:
            raise ValueError('Too many candidate components for the frozen safety limit')
        candidate = fits[0]['ica'].apply(raw.copy(), exclude=selected, verbose='ERROR') if selected else raw.copy()
        energy = energy_check(raw.get_data(picks=good), candidate.get_data(picks=good))
        audit['energy_check'] = energy
        if not energy['numerical_guard_passed']:
            raise ValueError('Candidate exceeded the frozen signal-energy guard')
        audit['applied_components'] = selected
        status = 'ica_candidate_experimental' if selected else 'car_only_no_agreed_artifact'
    except Exception as error:
        # A failed method is explicit and reversible, never counted as clean.
        candidate = raw.copy()
        audit['reason'] = f'{type(error).__name__}: {error}'
    if interpolate and bads and status != 'car_only_unresolved':
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                candidate.interpolate_bads(reset_bads=True, verbose='ERROR')
                candidate.set_eeg_reference('average', projection=False, verbose='ERROR')
            audit['interpolation_warnings'] = [str(w.message) for w in caught]
            audit['interpolated_channels'] = bads
        except Exception as error:
            candidate = raw.copy()
            audit.update(applied_components=[], interpolated_channels=[],
                         reason=f'Interpolation failed: {type(error).__name__}: {error}')
            status = 'car_only_unresolved'
    corrected = candidate.get_data()*1e6
    if corrected.shape != filtered.shape or not np.isfinite(corrected).all():
        raise ValueError('Invalid final array; no success status allowed')
    audit['status'] = status
    audit['channel_peak_to_peak_before_uv'] = np.ptp(referenced, axis=1).tolist()
    audit['channel_peak_to_peak_after_uv'] = np.ptp(corrected, axis=1).tolist()
    return dict(filtered_uv=filtered, referenced_uv=referenced, candidate_uv=corrected,
                audit=audit, components=component_rows, fits=fits)


def select_pilot(rows):
    participants = sorted({r['participant_id'] for r in rows})
    indices = np.unique(np.rint(np.linspace(0, len(participants)-1, min(4, len(participants)))).astype(int))
    selected = []
    for index in indices:
        for condition in ('blindfolded', 'eyes_open'):
            matches = [r for r in rows if r['participant_id'] == participants[index] and r['condition'] == condition]
            if not matches:
                raise ValueError('Pilot selection lacks a condition')
            selected.append(min(matches, key=lambda r: int(r['trial_position'])))
    return selected


def safe_child(parent, value):
    path = (parent/str(value)).resolve()
    if not path.is_relative_to(parent.resolve()):
        raise ValueError('Manifest path escapes its input folder')
    return path


def load_inputs(root):
    derived = root/'data/derived'
    active_path = derived/'ACTIVE_ANALYSIS.json'
    active = json.loads(active_path.read_text(encoding='utf-8'))
    prep = derived/'provisional_preprocessing_v1'
    summary_path = prep/'processing_summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    manifest = prep/'processing_manifest_private.csv'
    frozen_path = safe_child(derived, active['all_trials_manifest'])
    if sha(manifest) != summary['processing_manifest_sha256'] or sha(frozen_path) != active['all_trials_sha256']:
        raise ValueError('Frozen input manifest checksum mismatch')
    rows, frozen_rows = read_csv(manifest), read_csv(frozen_path)
    frozen = {r['trial_id']: r for r in frozen_rows}
    if len(rows) != 352 or len(frozen_rows) != 352 or len(frozen) != 352 or len({r['trial_id'] for r in rows}) != 352:
        raise ValueError('Expected all 352 unique trial audit rows')
    people = {r['participant_id'] for r in rows}
    cells = {(r['participant_id'], r['condition'], r['object_code']) for r in rows}
    if len(people) != 22 or cells != {(p, c, f'O{n:02d}') for p in people for c in ('blindfolded', 'eyes_open') for n in range(1, 9)}:
        raise ValueError('Incomplete 22-participant/16-trial coverage')
    for row in rows:
        if row['trial_id'] not in frozen:
            raise ValueError('Trial identity differs from active analysis')
        for key in ('participant_id', 'condition', 'object_code', 'source_sha256', 'filtered_sha256',
                    'reference_start_sample', 'touch_start_sample', 'touch_end_sample'):
            if row[key] != frozen[row['trial_id']][key]:
                raise ValueError('Frozen timing/source identity mismatch')
    protected = [active_path, manifest, summary_path, frozen_path]
    for key in ('features', 'analysis_dataset', 'ml_summary', 'intervals', 'feature_schema'):
        protected.append(safe_child(derived, active[key]))
    for folder in derived.glob('prototype_*'):
        if folder.is_dir():
            protected.extend(p for p in folder.rglob('*') if p.is_file())
    return rows, prep, protected


def save_plot(result, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.signal import welch
    audit = result['audit']
    before, after = result['referenced_uv'], result['candidate_uv']
    times = (np.arange(before.shape[1])+audit['sample_origin'])/FS
    figure, axes = plt.subplots(3, 1, figsize=(11, 10))
    axes[0].plot(times, before[0], label='CAR-only AF3', alpha=.7, lw=.8)
    axes[0].plot(times, after[0], label='Candidate AF3', alpha=.8, lw=.8)
    axes[0].axvline(audit['touch_start_sample']/FS, color='#f59e0b', ls='--', label='Touch marker')
    axes[0].set(xlabel='Seconds from original recording start', ylabel='Microvolts', title='One illustrative channel; not artifact ground truth')
    axes[0].legend()
    for values, name in ((result['filtered_uv'], 'Filter only'), (before, 'CAR only'), (after, 'Candidate')):
        f, power = welch(values, fs=FS, nperseg=256, noverlap=128, axis=-1)
        axes[1].semilogy(f, np.maximum(power.mean(axis=0), 1e-12), label=name)
    axes[1].set(xlim=(1, 45), xlabel='Hz', ylabel='Mean channel PSD (uV squared/Hz)', title='Reference effects separated from ICA effects')
    axes[1].legend()
    x = np.arange(14)
    axes[2].bar(x-.18, np.ptp(before, axis=1), .36, label='CAR only', color='#6366f1')
    axes[2].bar(x+.18, np.ptp(after, axis=1), .36, label='Candidate', color='#14b8a6')
    axes[2].set(xticks=x, xticklabels=EEG_CHANNELS, ylabel='Peak-to-peak (uV)', title='Lower amplitude alone does not establish better brain-signal recovery')
    axes[2].legend()
    figure.suptitle(f"Experimental ICA preprocessing | {audit['status']}")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def run(root, output, scope='pilot', reference_notebook=None, profile='rank'):
    root, output = Path(root).resolve(), Path(output).resolve()
    if scope not in ('pilot', 'all'):
        raise ValueError('Scope must be pilot or all')
    if profile not in ('rank', 'variance99'):
        raise ValueError('Unknown fixed ICA profile')
    if output.parent != root/'data/derived':
        raise ValueError('Use a new direct child of data/derived for this experiment')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output is not empty; no overwrite or automatic resume')
    software = {name: importlib.metadata.version(name) for name in ('mne', 'numpy', 'scipy', 'mne-icalabel', 'onnxruntime')}
    rows, prep, protected = load_inputs(root)
    selected = select_pilot(rows) if scope == 'pilot' else rows
    for row in selected:
        protected += [safe_child(root/'data/raw_eeg', row['source_file']), safe_child(prep, row['filtered_file'])]
    before_hashes = {str(p.relative_to(root)): sha(p) for p in protected}
    plan = dict(PLAN, created_utc=datetime.now(timezone.utc).isoformat(), scope=scope, profile=profile,
                selected_trial_ids=[r['trial_id'] for r in selected], selected_count=len(selected),
                software=software, code_sha256=sha(Path(__file__)),
                protected_inputs_sha256=before_hashes)
    plan['optimizer_implementation_sha256'] = sha(Path(inspect.getsourcefile(inspect.unwrap(mne.preprocessing.infomax))))
    if profile == 'variance99':
        plan['components'] = 'PCA variance fraction 0.99 as in the reference notebook; unmodeled PCA dimensions retained by ICA.apply'
        plan['profile_context'] = 'Separate numerical follow-up to the rank-profile pilot; not an outcome-based model search'
    if reference_notebook is not None:
        plan['reference_notebook_sha256'] = sha(Path(reference_notebook))
    output.mkdir(parents=True, exist_ok=True)
    for folder in ('signals', 'plots', 'transforms'):
        (output/folder).mkdir()
    plan_path = output/'cleaning_plan.json'
    plan_path.write_text(json.dumps(plan, indent=2)+'\n', encoding='utf-8')
    plan_hash = sha(plan_path)
    audit_rows, component_rows = [], []
    for number, row in enumerate(selected, 1):
        identifier = row['trial_id']
        try:
            raw, import_warnings, _ = load_trial(safe_child(root/'data/raw_eeg', row['source_file']),
                                                row['source_sha256'], int(row['record_samples']))
            path = safe_child(prep, row['filtered_file'])
            if sha(path) != row['filtered_sha256']:
                raise ValueError('Saved filtered source checksum changed')
            with np.load(path, allow_pickle=False) as saved:
                filtered = saved['filtered_uv']
                if (saved['channel_names'].tolist() != list(EEG_CHANNELS) or int(saved['sample_rate_hz']) != FS
                        or str(saved['raw_source_sha256'].item()) != row['source_sha256']):
                    raise ValueError('Saved channel/rate/source identity mismatch')
                for key in ('reference_start_sample', 'touch_start_sample', 'touch_end_sample'):
                    if int(saved[key]) != int(row[key]):
                        raise ValueError('Saved analysis bounds mismatch')
            reproduced = filter_recording(raw)
            if not np.array_equal(reproduced, filtered):
                raise ValueError('Existing full-record filtering did not reproduce exactly')
            bounds = [int(row[k]) for k in ('reference_start_sample', 'touch_start_sample', 'touch_end_sample')]
            result = clean_trial(raw, filtered, bounds, profile=profile)
            audit = dict(trial_id=identifier, participant_id=row['participant_id'], condition=row['condition'],
                         **result['audit'], source_sha256=row['source_sha256'],
                         source_filtered_sha256=row['filtered_sha256'], import_warnings=import_warnings)
            target = output/'signals'/f'{identifier}.npz'
            np.savez_compressed(target, filtered_uv=result['filtered_uv'], referenced_uv=result['referenced_uv'],
                                candidate_uv=result['candidate_uv'], sample_origin=bounds[0],
                                reference_start_sample=bounds[0], touch_start_sample=bounds[1], touch_end_sample=bounds[2],
                                channel_names=np.asarray(EEG_CHANNELS), sample_rate_hz=FS, status=audit['status'])
            audit['signal_sha256'] = sha(target)
            for fit in result['fits']:
                seed = fit['audit']['seed']
                fit['ica'].save(output/'transforms'/f'{identifier}_{seed}-ica.fif', overwrite=False, verbose='ERROR')
            component_rows.extend(dict(trial_id=identifier, **r) for r in result['components'])
            save_plot(result, output/'plots'/f'{identifier}.png')
        except Exception as error:
            audit = dict(trial_id=identifier, participant_id=row['participant_id'], condition=row['condition'],
                         status='failed_unresolved', reason=f'{type(error).__name__}: {error}',
                         scientific_artifact_validation=False, applied_components=[], interpolated_channels=[])
        audit_rows.append(audit)
        print(f"ICA experiment {number}/{len(selected)} | {identifier} | {audit['status']}", flush=True)
    (output/'trial_audit_private.json').write_text(json.dumps(audit_rows, indent=2)+'\n', encoding='utf-8')
    columns = ['trial_id', 'component', 'label_seed_42', 'score_seed_42', 'label_seed_2026', 'score_seed_2026',
               'matched_absolute_correlation', 'removal_candidate', 'matched_component_seed_2026']
    write_csv(output/'components_private.csv', component_rows, columns)
    unchanged = before_hashes == {str(p.relative_to(root)): sha(p) for p in protected}
    if not unchanged or sha(plan_path) != plan_hash:
        raise ValueError('Protected input or frozen plan changed during the experiment')
    counts = Counter(r['status'] for r in audit_rows)
    summary = dict(status='experiment_complete_not_promoted', scope=scope, profile=profile, source_dataset_trials=352,
                   gate_version=PLAN['gate_version'],
                   processed_trials=len(audit_rows), expected_trials=len(selected),
                   status_counts=dict(counts), excluded_trials=0,
                   candidate_trials=sum(bool(r['applied_components']) for r in audit_rows),
                   components_applied=sum(len(r['applied_components']) for r in audit_rows),
                   protected_inputs_unchanged=unchanged, active_pointer_changed=False,
                   scientific_artifact_validation=False, ml_recomputed=False, app_changed=False,
                   plan_sha256=plan_hash,
                   output_sha256={p.relative_to(output).as_posix(): sha(p) for p in output.rglob('*') if p.is_file()})
    (output/'cleaning_summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    report = ['# Experimental ICA preprocessing', '',
              '**Candidate signal processing only; not validated artifact correction or a replacement model.**', '',
              f"Scope: {scope}. Trial audit rows: {len(audit_rows)} of {len(selected)}. Original dataset: 352 trials.",
              f"Fixed component profile: {profile}.",
              f"Status counts: {dict(counts)}.",
              f"Trials with components experimentally removed: {summary['candidate_trials']}; components: {summary['components_applied']}.", '',
              '## Fixed adaptations', '',
              '- Full-record original 1-45 Hz filtering reproduced exactly before analysis cropping.',
              '- Confirmed reference/touch timing unchanged; no trial, epoch or sample rejection.',
              '- Average reference and extended Infomax; independent fits per recording with seeds 42 and 2026.',
              '- Numerical stopping checks use observed optimizer state, not n_iter_ alone; the returned counter can equal the cap on successful early termination.',
              '- Template channel positions are approximate, not measured head geometry.',
              '- Only repeatable high-score eye/muscle components may be removed under frozen numerical safeguards.',
              '- ICLabel is outside its recommended 1-100 Hz preprocessing domain; probabilities are not verified artifact truth.',
              '- Exact-flat channel detection is limited; it does not reproduce all PyPREP methods.',
              '- All statuses and failures are retained. CAR-only fallbacks are not cleaned-trial successes.', '',
              '## Interpretation and next gate', '',
              'Lower amplitude or smoother traces do not establish preserved neural activity. Two-seed agreement is same-data initialization repeatability, not artifact ground truth.',
              'The small deterministic pilot is an engineering check, not a representative sample or scientific validation.',
              'Inspect candidate component identities and signal changes before any full-dataset comparison. Do not replace the active pipeline based on these charts or on better prediction scores alone.',
              'Any later comparison must include filter-only and CAR-only controls, preserve all 352 trial rows and use the original participant-separated evaluation. Do not evaluate only successful corrections.',
              'Current app, dataset pointer, questionnaire results, EEG statistics and model files remain unchanged.', '',
              '## Files', '',
              '- [Frozen plan](cleaning_plan.json)', '- [Summary and checksums](cleaning_summary.json)',
              '- [Complete trial audit](trial_audit_private.json)', '- [Matched component decisions](components_private.csv)',
              '- [Candidate arrays](signals/)', '- [Saved ICA transforms](transforms/)', '',
              'Array columns cover only the analysis interval. `sample_origin` is the original reference-start sample; touch/stop indices remain absolute. Do not interpret them as full-record arrays.', '',
              '## Before/after plots', '']
    report += [f"- [{r['trial_id']}](plots/{r['trial_id']}.png): {r['status']}" for r in audit_rows]
    report += ['', '## Method references', '',
               '[MNE ICA](https://mne.tools/stable/generated/mne.preprocessing.ICA.html) and '
               '[ICLabel assumptions](https://mne.tools/mne-icalabel/stable/generated/examples/00_iclabel.html).', '',
               'Private coded research outputs; do not publish source recordings, waveforms or participant-level audits.']
    (output/'CLEANING_REPORT.md').write_text('\n'.join(report)+'\n', encoding='utf-8')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scope', choices=('pilot', 'all'), default='pilot')
    parser.add_argument('--reference-notebook', type=Path)
    parser.add_argument('--profile', choices=('rank', 'variance99'), default='rank')
    args = parser.parse_args(argv)
    run(args.root, args.output, args.scope, args.reference_notebook, args.profile)


if __name__ == '__main__':
    main()
