"""Outcome-blind all-trial filter/CAR/ocular-only feature comparison."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from tactisense.paths import ROOT
from tactisense.ingestion.eeg_audit import EEG_CHANNELS, read_csv, write_csv
from tactisense.features.eeg_features import FEATURES, CONFIG, band_features, period_psd
from tactisense.preprocessing.eeg_all_data import sha
from tactisense.preprocessing.eeg_pilot import filter_recording
from tactisense.preprocessing.eeg_quality import load_trial
from tactisense.preprocessing.eeg_ica_cleaning import (
    FS, PLAN, clean_trial, load_inputs, safe_child,
)

BRANCHES = ('filter_only', 'car_only', 'ocular_only')
ARRAY_KEYS = ('filtered_uv', 'referenced_uv', 'candidate_uv')


def extract_features(data, bounds):
    """Cropped arrays retain absolute marker metadata, not zero-based markers."""
    a, b, c = bounds
    if data.shape != (14, c-a):
        raise ValueError('Cropped signal does not match original sample origin')
    result = {}
    for name, spans in (('reference', [[0, b-a]]), ('touch', [[b-a, c-a]])):
        f, density, _ = period_psd(data, spans)
        result[name] = band_features(f, density)
    result['delta'] = result['touch']-result['reference']
    return {f'{period}_{key}': float(value)
            for period in ('reference', 'touch', 'delta')
            for key, value in zip(FEATURES, result[period], strict=True)}


def verify_baseline(actual, frozen):
    """No approximate baseline substitution or silent feature omission."""
    if set(actual) != set(frozen)-{'trial_id'}:
        raise ValueError('Frozen baseline feature schema differs')
    if not np.array_equal([actual[k] for k in actual], [float(frozen[k]) for k in actual]):
        raise ValueError('Original feature baseline did not reproduce exactly')


def process_trial(task):
    root, prep, output, row = task
    root, prep, output = Path(root), Path(prep), Path(output)
    identifier = row['trial_id']
    with threadpool_limits(limits=1):
        raw, import_warnings, _ = load_trial(
            safe_child(root/'data/raw_eeg', row['source_file']),
            row['source_sha256'], int(row['record_samples']))
        path = safe_child(prep, row['filtered_file'])
        if sha(path) != row['filtered_sha256']:
            raise ValueError('Filtered-source checksum mismatch')
        bounds = [int(row[k]) for k in ('reference_start_sample', 'touch_start_sample', 'touch_end_sample')]
        with np.load(path, allow_pickle=False) as saved:
            filtered = saved['filtered_uv']
            if (saved['channel_names'].tolist() != list(EEG_CHANNELS)
                    or int(saved['sample_rate_hz']) != FS
                    or str(saved['raw_source_sha256'].item()) != row['source_sha256']
                    or any(int(saved[k]) != int(row[k]) for k in
                           ('reference_start_sample', 'touch_start_sample', 'touch_end_sample'))):
                raise ValueError('Channel/rate/source/timing identity mismatch')
        if not np.array_equal(filter_recording(raw), filtered):
            raise ValueError('Full-record original filtering did not reproduce exactly')
        result = clean_trial(raw, filtered, bounds, profile='rank',
                             removable_labels=('eye blink',), interpolate=False)
        audit = dict(trial_id=identifier, participant_id=row['participant_id'],
                     condition=row['condition'], object_code=row['object_code'],
                     **result['audit'], import_warnings=import_warnings,
                     source_sha256=row['source_sha256'], filtered_sha256=row['filtered_sha256'])
        # Save all candidates/fallbacks, including fit failures; never subset successes.
        signal_path = output/'signals'/f'{identifier}.npz'
        np.savez_compressed(signal_path,
                            **{key: result[key] for key in ARRAY_KEYS},
                            sample_origin=bounds[0], reference_start_sample=bounds[0],
                            touch_start_sample=bounds[1], touch_end_sample=bounds[2],
                            channel_names=np.asarray(EEG_CHANNELS), sample_rate_hz=FS,
                            status=audit['status'])
        for fit in result['fits']:
            fit['ica'].save(output/'transforms'/f"{identifier}_{fit['audit']['seed']}-ica.fif",
                            overwrite=False, verbose='ERROR')
        features = {branch: dict(trial_id=identifier, **extract_features(result[key], bounds))
                    for branch, key in zip(BRANCHES, ARRAY_KEYS, strict=True)}
    return audit, [dict(trial_id=identifier, **r) for r in result['components']], features


def feature_changes(feature_rows):
    """Compare native units separately, never average power and fractions together."""
    changes = []
    for candidate, control in (('car_only', 'filter_only'), ('ocular_only', 'car_only')):
        for key in feature_rows[control][0]:
            if key == 'trial_id':
                continue
            left = np.array([r[key] for r in feature_rows[control]])
            right = np.array([r[key] for r in feature_rows[candidate]])
            changes.append(dict(candidate=candidate, control=control, feature=key,
                                units='uV squared' if key.endswith('_absolute') else 'fraction',
                                mean_signed_change=float(np.mean(right-left)),
                                median_absolute_change=float(np.median(np.abs(right-left))),
                                max_absolute_change=float(np.max(np.abs(right-left)))))
    return changes


def run(root, output, workers=4):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.parent != root/'data/derived' or workers not in range(1, 5):
        raise ValueError('Use a fresh direct child of data/derived and 1-4 workers')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output is nonempty; no overwrite or automatic resume')
    rows, prep, protected = load_inputs(root)
    active = json.loads((root/'data/derived/ACTIVE_ANALYSIS.json').read_text(encoding='utf-8'))
    frozen_path = safe_child(root/'data/derived', active['features'])
    if sha(frozen_path) != active['features_sha256']:
        raise ValueError('Active feature checksum mismatch')
    frozen_rows = read_csv(frozen_path)
    frozen = {r['trial_id']: r for r in frozen_rows}
    if len(frozen_rows) != 352 or set(frozen) != {r['trial_id'] for r in rows}:
        raise ValueError('Frozen feature coverage differs')
    for row in rows:
        protected.extend((safe_child(root/'data/raw_eeg', row['source_file']),
                          safe_child(prep, row['filtered_file'])))
    protected.extend((Path(__file__), Path(__file__).with_name('eeg_ica_cleaning.py'),
                      root/'tactisense/features/eeg_features.py'))
    before = {str(p.relative_to(root)): sha(p) for p in protected}
    plan = dict(PLAN, created_utc=datetime.now(timezone.utc).isoformat(),
                profile='rank', scope='all', workers=workers,
                removable_labels=['eye blink'], interpolation='Disabled: isolate ocular-only change',
                branches=list(BRANCHES), feature_config=CONFIG,
                trial_ids=[r['trial_id'] for r in rows], protected_inputs_sha256=before,
                software={k: importlib.metadata.version(k) for k in
                          ('mne', 'numpy', 'scipy', 'mne-icalabel', 'onnxruntime')},
                exploratory=True, model_training=False, targets_loaded=False,
                selection='Fixed rank profile; no selection by prediction errors or ratings',
                fallback='Keep CAR when ICA is unresolved/no eligible eye component; explicit filter fallback if too many flat channels',
                baseline_verification='All 420 features per trial must reproduce original exported values exactly')
    output.mkdir(parents=True, exist_ok=True)
    (output/'signals').mkdir()
    (output/'transforms').mkdir()
    plan_path = output/'comparison_plan.json'
    plan_path.write_text(json.dumps(plan, indent=2)+'\n', encoding='utf-8')
    plan_hash = sha(plan_path)
    completed, failures = {}, []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(process_trial, (str(root), str(prep), str(output), row)): row for row in rows}
        for future in as_completed(futures):
            row = futures[future]
            try:
                audit, components, features = future.result()
                verify_baseline({k: v for k, v in features['filter_only'].items() if k != 'trial_id'},
                                frozen[row['trial_id']])
                completed[row['trial_id']] = (audit, components, features)
                state = audit['status']
            except Exception as error:
                failures.append(dict(trial_id=row['trial_id'], status='failed_unresolved',
                                     reason=f'{type(error).__name__}: {error}'))
                state = 'failed_unresolved'
            print(f"Ocular comparison {len(completed)+len(failures)}/352 | {row['trial_id']} | {state}", flush=True)
    audits = [completed[r['trial_id']][0] for r in rows if r['trial_id'] in completed]+failures
    (output/'trial_audit_private.json').write_text(json.dumps(audits, indent=2)+'\n', encoding='utf-8')
    unchanged = before == {str(p.relative_to(root)): sha(p) for p in protected}
    if not unchanged or sha(plan_path) != plan_hash:
        raise ValueError('Protected input/code or frozen plan changed during experiment')
    if failures:
        (output/'incomplete_summary.json').write_text(json.dumps(dict(
            status='incomplete_no_comparison_claim', completed=len(completed), failures=failures), indent=2), encoding='utf-8')
        raise ValueError('Incomplete features: retained failure audit; no all-trial comparison exported')
    components = [c for row in rows for c in completed[row['trial_id']][1]]
    if components:
        write_csv(output/'components_private.csv', components, list(components[0]))
    features = {branch: [completed[row['trial_id']][2][branch] for row in rows] for branch in BRANCHES}
    for branch in BRANCHES:
        write_csv(output/f'{branch}_features_private.csv', features[branch], list(features[branch][0]))
    changes = feature_changes(features)
    write_csv(output/'feature_changes_private.csv', changes, list(changes[0]))
    counts = dict(Counter(a['status'] for a in audits))
    removed = sum(len(a['applied_components']) for a in audits)
    candidate_trials = sum(bool(a['applied_components']) for a in audits)
    summary = dict(status='complete_exploratory_not_promoted', trials=352, participants=22,
                   branches=list(BRANCHES), features_per_period=140, status_counts=counts,
                   ocular_candidate_trials=candidate_trials, ocular_components_applied=removed,
                   excluded_trials=0, interpolated_channels=0, muscle_components_removed=0,
                   baseline_features_exactly_reproduced=True, protected_inputs_unchanged=True,
                   scientific_artifact_validation=False, ml_recomputed=False,
                   app_changed=False, active_pointer_changed=False, plan_sha256=plan_hash)
    report = [
        '# Ocular-only preprocessing comparison', '',
        'Status: complete exploratory comparison, not promoted to the active pipeline.', '',
        'All 352 trials from 22 participants are present in every branch. No trial or sample rejection.',
        'The original 1-45 Hz full-record filter and all 420 baseline features per trial reproduced exactly.', '',
        '## Three matched branches', '',
        '- Filter only: existing original preprocessing.',
        '- CAR only: common average reference control, without ICA removal.',
        '- Ocular only: CAR plus eligible eye-blink-labelled ICA candidates; explicit fallbacks retained.', '',
        f'Status counts: {counts}.',
        f'Eye-candidate removal applied in {candidate_trials} trials ({removed} components).',
        'Muscle-labelled components were retained. No interpolation was enabled.', '',
        '## Fixed rule and limitations', '',
        'Rank-profile extended Infomax, seeds 42/2026, observed optimizer stopping checks, '
        'same eye label with both scores >=0.90 and matched absolute source correlation >=0.90. '
        'The existing component-count/energy safeguards are unchanged.',
        'These labels and safeguards are experimental, not independently verified artifact truth. '
        'The 1-45 Hz data differ from ICLabel training recommendations. '
        'The policy was informed by a pilot from this same cohort; this is exploratory, not external validation.',
        'A CAR-only fallback is not a successful artifact correction. A filter-only fallback is not CAR.', '',
        'Feature changes use native units and are descriptive. Lower power does not mean better brain-signal recovery. '
        'Prediction performance has NOT been recomputed here; no improvement claim is made.',
        'Raw data, active analysis, previous statistics, saved models and Streamlit are unchanged.', '',
        '## Outputs', '',
        '- [Plan and input hashes](comparison_plan.json)',
        '- [Full trial/failure audit](trial_audit_private.json)',
        '- [Component decisions](components_private.csv)',
        '- [Filter-only features](filter_only_features_private.csv)',
        '- [CAR-only features](car_only_features_private.csv)',
        '- [Ocular-only features](ocular_only_features_private.csv)',
        '- [Native-unit feature changes](feature_changes_private.csv)',
        '- [Cropped signal arrays](signals/)', '- [Saved transforms](transforms/)', '',
        'Arrays start at the original reference-start sample; marker metadata remain absolute. '
        'Delta predictors are touch minus reference, using the unchanged Welch configuration.', '',
        'Private participant-level research outputs; not for public GitHub distribution.',
    ]
    (output/'COMPARISON_REPORT.md').write_text('\n'.join(report)+'\n', encoding='utf-8')
    summary['output_sha256'] = {p.relative_to(output).as_posix(): sha(p) for p in output.rglob('*') if p.is_file()}
    (output/'comparison_summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args(argv)
    run(args.root, args.output, args.workers)


if __name__ == '__main__':
    main()
