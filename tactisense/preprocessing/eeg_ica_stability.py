"""Exploratory ICA initialization stability only: no artifact labels or removal."""

from tactisense.paths import ROOT

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import combinations
import json
from pathlib import Path
import platform
import warnings

import numpy as np
import scipy
from scipy.optimize import linear_sum_assignment
import sklearn
from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from tactisense.ingestion.eeg_audit import EEG_CHANNELS, read_csv, write_csv


PLAN = dict(status='exploratory_initialization_stability_not_artifact_validation',
            seeds=[0, 42, 2026], channels=14, trials=352, participants=22,
            input='Existing full-record filtered EEG, then contiguous reference-start to touch-end only',
            filter='Unchanged full-record 1-45 Hz filter; no second filtering, rereferencing, clipping or masking',
            fitting='Separate single-record ICA; never pool people or recordings; original samples retained',
            parameters=dict(algorithm='parallel', whiten='unit-variance', fun='logcosh',
                            whiten_solver='svd', max_iter=1000, tol=1e-4),
            matching='All three seed pairs; maximize sum absolute Pearson source correlations using one-to-one assignment',
            convergence='No ConvergenceWarning and finite source/matrix/reconstruction arrays; warnings retained',
            summaries='Validated numerical comparisons require both fits converged; other correlations explicitly unvalidated',
            thresholds='No pass/fail stability threshold; report distributions and denominators',
            failures='Retain all trial/seed rows and reasons, no retries, alternate solvers or silent omission',
            limitations='Same-sample initialization repeatability only; not time-resampling stability, artifact identity, emotion specificity or prediction improvement',
            excluded_trials=0, corrected_trials=0, removed_components=0,
            targets_loaded=False, prediction_models_trained=False)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def match_components(left, right):
    """Match source columns, allowing ICA's arbitrary sign, scale and ordering."""
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if a.ndim != 2 or a.shape != b.shape or min(a.shape) < 2:
        raise ValueError('Expected matching sample-by-component arrays')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Nonfinite source arrays')
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)
    an, bn = np.linalg.norm(a, axis=0), np.linalg.norm(b, axis=0)
    if (an == 0).any() or (bn == 0).any():
        raise ValueError('Constant component cannot be correlated')
    matrix = np.clip(np.abs((a / an).T @ (b / bn)), 0, 1)
    rows, columns = linear_sum_assignment(matrix, maximize=True)
    return columns.tolist(), matrix[rows, columns]


def fit_once(data, seed, parameters=None):
    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or data.shape[0] <= data.shape[1] or not np.isfinite(data).all():
        raise ValueError('Invalid ICA sample-by-channel data')
    if np.linalg.matrix_rank(data - data.mean(axis=0)) != data.shape[1]:
        raise ValueError('Full-rank input required for fixed all-component diagnostic')
    model = FastICA(n_components=data.shape[1], random_state=seed,
                    **(PLAN['parameters'] if parameters is None else parameters))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        sources = model.fit_transform(data.copy())
    reconstructed = model.inverse_transform(sources)
    if not all(np.isfinite(v).all() for v in (sources, model.components_, model.mixing_, model.mean_, reconstructed)):
        raise ValueError('Nonfinite fitted arrays')
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return dict(seed=seed, status='converged' if converged else 'nonconverged',
                iterations=int(model.n_iter_), warning_categories=';'.join(w.category.__name__ for w in caught),
                warnings=' | '.join(str(w.message) for w in caught), reason='',
                reconstruction_max_abs_uv=float(np.max(np.abs(reconstructed - data)))), sources, model


def inspect_trial(task):
    row, path, transform_path = task
    identifier = row['trial_id']
    fits, pairs, matched_rows, models, sources = [], [], [], {}, {}
    try:
        path = Path(path)
        if sha(path) != row['filtered_sha256']:
            raise ValueError('Filtered source checksum mismatch')
        with np.load(path, allow_pickle=False) as saved:
            if list(saved['channel_names']) != list(EEG_CHANNELS) or int(saved['sample_rate_hz']) != 128:
                raise ValueError('Channel/rate mismatch')
            for key in ('reference_start_sample', 'touch_start_sample', 'touch_end_sample'):
                if int(saved[key]) != int(row[key]):
                    raise ValueError('Saved timing mismatch')
            a, b, c = (int(row[k]) for k in ('reference_start_sample', 'touch_start_sample', 'touch_end_sample'))
            original = saved['filtered_uv']
            if original.shape != (14, int(row['record_samples'])) or not 0 <= a < b < c <= original.shape[1]:
                raise ValueError('Invalid saved shape/timing')
            data = original[:, a:c].T.copy()
    except Exception as error:
        data = None
        load_error = f'{type(error).__name__}: {error}'
    for seed in PLAN['seeds']:
        try:
            if data is None:
                raise ValueError(load_error)
            result, source, model = fit_once(data, seed)
            sources[seed], models[seed] = source, model
        except Exception as error:
            result = dict(seed=seed, status='failed', iterations='', warning_categories='', warnings='',
                          reason=f'{type(error).__name__}: {error}', reconstruction_max_abs_uv='')
        fits.append(dict(trial_id=identifier, participant_id=row['participant_id'],
                         input_samples=0 if data is None else len(data), **result))
    status = {r['seed']: r['status'] for r in fits}
    for left, right in combinations(PLAN['seeds'], 2):
        result = dict(trial_id=identifier, seed_left=left, seed_right=right,
                      status='unavailable', minimum_abs_correlation='', median_abs_correlation='',
                      mean_abs_correlation='', reason='At least one fit failed')
        if left in sources and right in sources:
            try:
                columns, values = match_components(sources[left], sources[right])
                valid = status[left] == status[right] == 'converged'
                result.update(status='both_converged' if valid else 'unvalidated_nonconverged',
                              minimum_abs_correlation=float(values.min()), median_abs_correlation=float(np.median(values)),
                              mean_abs_correlation=float(values.mean()), reason='' if valid else 'Includes nonconverged fit')
                matched_rows.extend(dict(trial_id=identifier, seed_left=left, seed_right=right, status=result['status'],
                                         component_left=i, component_right=j, absolute_correlation=float(v))
                                    for i, (j, v) in enumerate(zip(columns, values)))
            except Exception as error:
                result['reason'] = f'{type(error).__name__}: {error}'
        pairs.append(result)
    if models:
        seeds = [s for s in PLAN['seeds'] if s in models]
        np.savez_compressed(transform_path, seeds=np.array(seeds),
                            components=np.stack([models[s].components_ for s in seeds]),
                            mixing=np.stack([models[s].mixing_ for s in seeds]),
                            means=np.stack([models[s].mean_ for s in seeds]))
    return fits, pairs, matched_rows


def initialize_worker():
    global _thread_limiter
    _thread_limiter = threadpool_limits(limits=1)


def distribution(values):
    if not values:
        return dict(n=0, min=None, q25=None, median=None, q75=None, max=None)
    q = np.quantile(values, [0, .25, .5, .75, 1])
    return dict(n=len(values), **dict(zip(('min', 'q25', 'median', 'q75', 'max'), map(float, q))))


def run(root, output, workers=4):
    root, output = Path(root).resolve(), Path(output).resolve()
    if not 1 <= workers <= 4:
        raise ValueError('Workers must be between one and four')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output is not empty; choose a new directory')
    derived = root / 'data/derived'
    active_path = derived / 'ACTIVE_ANALYSIS.json'
    active = json.loads(active_path.read_text(encoding='utf-8'))
    prep = derived / 'provisional_preprocessing_v1'
    manifest = prep / 'processing_manifest_private.csv'
    summary_path = prep / 'processing_summary.json'
    prior = json.loads(summary_path.read_text(encoding='utf-8'))
    if sha(manifest) != prior['processing_manifest_sha256']:
        raise ValueError('Processing manifest checksum mismatch')
    all_path = derived / active['all_trials_manifest']
    if sha(all_path) != active['all_trials_sha256']:
        raise ValueError('Active manifest checksum mismatch')
    frozen_rows = read_csv(all_path)
    frozen = {r['trial_id']: r for r in frozen_rows}
    rows = read_csv(manifest)
    if len(rows) != 352 or len(frozen_rows) != 352 or len(frozen) != 352 or len({r['trial_id'] for r in rows}) != 352:
        raise ValueError('Expected 352 unique source trials')
    counts = Counter(r['participant_id'] for r in rows)
    if len(counts) != 22 or set(counts.values()) != {16} or set(frozen) != {r['trial_id'] for r in rows}:
        raise ValueError('Incomplete participant coverage')
    for r in rows:
        for key in ('participant_id', 'condition', 'filtered_sha256', 'reference_start_sample', 'touch_start_sample', 'touch_end_sample'):
            if r[key] != frozen[r['trial_id']][key]:
                raise ValueError('Active input mismatch')
    protected = [active_path, manifest, summary_path, all_path, derived / active['features'],
                 derived / active['analysis_dataset'], derived / active['ml_summary']]
    for folder in ('prototype_model_v1', 'prototype_selected_model_v2'):
        protected.extend(p for p in (derived / folder).glob('*.*') if p.is_file())
    before = {str(p.relative_to(root)): sha(p) for p in protected}
    output.mkdir(parents=True, exist_ok=True)
    (output / 'transforms').mkdir()
    plan = dict(PLAN, code_sha256=sha(Path(__file__)), input_sha256=before,
                software=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__))
    plan_path = output / 'stability_plan.json'
    plan_path.write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
    plan_hash = sha(plan_path)
    tasks = []
    for r in rows:
        path = (prep / r['filtered_file']).resolve()
        if not path.is_relative_to(prep):
            raise ValueError('Unexpected filtered path')
        tasks.append((r, str(path), str(output / 'transforms' / f"{r['trial_id']}.npz")))
    fits, pairs, components = [], [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker) as executor:
        for number, (f, p, c) in enumerate(executor.map(inspect_trial, tasks), 1):
            fits.extend(f); pairs.extend(p); components.extend(c)
            if number % 16 == 0:
                print(f'ICA stability {number}/352; no components removed', flush=True)
    if before != {str(p.relative_to(root)): sha(p) for p in protected} or sha(plan_path) != plan_hash:
        raise ValueError('Protected inputs or frozen plan changed')
    if len(fits) != 1056 or len(pairs) != 1056:
        raise ValueError('Incomplete audit coverage')
    write_csv(output / 'fits_private.csv', fits, list(fits[0]))
    write_csv(output / 'pairs_private.csv', pairs, list(pairs[0]))
    write_csv(output / 'components_private.csv', components,
              ['trial_id', 'seed_left', 'seed_right', 'status', 'component_left', 'component_right', 'absolute_correlation'])
    valid = [p for p in pairs if p['status'] == 'both_converged']
    complete = [r['trial_id'] for r in rows if all(f['status'] == 'converged' for f in fits if f['trial_id'] == r['trial_id'])]
    result = dict(status='completed_no_artifact_method_qualified', trials=352, participants=22,
                  fit_status_counts=dict(Counter(f['status'] for f in fits)), pair_status_counts=dict(Counter(p['status'] for p in pairs)),
                  trials_all_three_converged=len(complete), excluded_trials=0, removed_components=0,
                  valid_pair_minimum_correlation=distribution([p['minimum_abs_correlation'] for p in valid]),
                  valid_pair_median_correlation=distribution([p['median_abs_correlation'] for p in valid]),
                  all_three_converged_trial_worst_match=distribution([min(p['minimum_abs_correlation'] for p in pairs if p['trial_id'] == i) for i in complete]),
                  reconstruction_max_abs_uv=distribution([f['reconstruction_max_abs_uv'] for f in fits if f['status'] != 'failed']),
                  plan_sha256=plan_hash, protected_inputs_unchanged=True,
                  filtered_sources_sha256={r['trial_id']: r['filtered_sha256'] for r in rows},
                  outputs_sha256={p.name: sha(p) for p in output.glob('*.csv')},
                  transform_sha256={p.name: sha(p) for p in (output / 'transforms').glob('*.npz')})
    (output / 'stability_summary.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if not k.endswith('sha256')}, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    run(args.root, args.output or args.root / 'data/derived/ica_stability_v1', args.workers)
