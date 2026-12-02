"""Prepare the all-SVR application bundle using the fixed ocular-only pipeline."""

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from tactisense.paths import ROOT
from tactisense.ingestion.eeg_audit import read_csv
from tactisense.ingestion.questionnaires import DIMENSIONS
from tactisense.features.eeg_features import CONFIG, FEATURES
from tactisense.analysis.eeg_mixed_models import load_inputs
from tactisense.analysis.eeg_rating_associations import align_ratings
from tactisense.preprocessing.eeg_all_data import sha
from tactisense.preprocessing.eeg_ica_cleaning import PLAN, clean_trial, safe_child
from tactisense.preprocessing.eeg_ocular_comparison import extract_features
from tactisense.ml.eeg_ml import GRIDS, array_hash, estimator, tune
from tactisense.ml.eeg_preprocessing_svr import align_features
from tactisense.ml.prototype_model import LIMITATION
from tactisense.ml.prototype_selected_model import (
    DEFAULT_MODEL, OCULAR_SVR_NOTE, SVR_ONLY_BY_TARGET, SelectedBundle,
    export_estimator, predict_numeric, validate_arrays,
)

PROCESSING_ID = 'ocular_only_rank_v1'
PIPELINE_FILES = ('tactisense/preprocessing/eeg_ica_cleaning.py',
                  'tactisense/preprocessing/eeg_pilot.py',
                  'tactisense/preprocessing/eeg_ocular_comparison.py',
                  'tactisense/features/eeg_features.py',
                  'tactisense/ml/prototype_ocular_model.py')


def preprocessing_spec():
    keys = ('sample_rate_hz', 'filter_hz', 'gate_version', 'montage', 'method',
            'extended', 'seeds', 'max_iter', 'label_backend', 'label_threshold',
            'matched_source_correlation', 'removal_count_limit', 'removal_energy_limit',
            'final_energy_ratio_bounds', 'bad_channel_rule', 'bad_channel_limit')
    return json.loads(json.dumps(dict(
        **{key: PLAN[key] for key in keys}, processing_id=PROCESSING_ID,
        profile='rank', removable_labels=['eye blink'], interpolation_enabled=False,
        failures='Explicit CAR-only fallback, or filter-only fallback for too many exact-flat channels',
        scientific_artifact_validation=False, automatic_trial_exclusion=False)))


def runtime_signature():
    return dict(software={k: importlib.metadata.version(k) for k in
                          ('mne', 'numpy', 'scipy', 'mne-icalabel', 'onnxruntime')},
                pipeline_code_sha256={name: sha(ROOT/name) for name in PIPELINE_FILES})


def validate_manifest(manifest):
    if (manifest.get('preprocessing_id') != PROCESSING_ID
            or manifest.get('preprocessing_spec') != preprocessing_spec()
            or manifest.get('runtime_signature') != runtime_signature()
            or manifest.get('artifact_free_certification') is not False):
        raise ValueError('Ocular model preprocessing/software differs from its training pipeline')
    required = {'feature_source', 'preprocessing_audit_source', 'comparison_summary_source'}
    if set(manifest.get('source_files', {})) != required:
        raise ValueError('Ocular bundle is missing its frozen feature/evaluation sources')
    for item in manifest['source_files'].values():
        if set(item) != {'path', 'sha256'}:
            raise ValueError('Invalid ocular source manifest')
        safe_child(ROOT, item['path'])


def process_recording(raw, filtered, bounds, *, fitter=None):
    """Exactly the independently evaluated policy, with no muscle removal/repair."""
    result = clean_trial(raw, filtered, bounds, profile='rank',
                         removable_labels=('eye blink',), interpolate=False, fitter=fitter)
    values = extract_features(result['candidate_uv'], bounds)
    delta = np.array([values['delta_'+key] for key in FEATURES])
    return delta, result['candidate_uv'], result['audit']


def train(output=DEFAULT_MODEL, *, root=ROOT):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.parent != root/'data/derived':
        raise ValueError('Use a fresh direct child of data/derived for the application bundle')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Model output is nonempty; existing bundles are never overwritten')
    source = root/'data/derived/ocular_three_model_comparison_v1'
    summary_path = source/'model_comparison_summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    comparison_plan = json.loads((source/'model_comparison_plan.json').read_text(encoding='utf-8'))
    if (summary['recommended_single_family'] != 'svr' or summary['failed_base_outer_models']
            or summary['excluded_trials'] or summary['trials'] != 352):
        raise ValueError('Expected the complete three-family comparison selecting SVR')
    protected = [summary_path]
    for name, digest in summary['output_sha256'].items():
        path = safe_child(source, name)
        if sha(path) != digest:
            raise ValueError('Model comparison output checksum mismatch')
        protected.append(path)
    for name, digest in comparison_plan['protected_inputs_sha256'].items():
        path = safe_child(root, name)
        if sha(path) != digest:
            raise ValueError('Frozen training/preprocessing source changed')
        protected.append(path)
    active = root/'data/derived/ACTIVE_ANALYSIS.json'
    metadata, _, columns, dataset_path = load_inputs(active)
    targets = dataset_path.parent/'targets_private.csv'
    y = align_ratings(metadata, read_csv(targets))
    prep = root/'data/derived/ocular_only_comparison_v1'
    feature_path = prep/'ocular_only_features_private.csv'
    x = align_features([r['trial_id'] for r in metadata], read_csv(feature_path))
    groups = np.array([r['participant_id'] for r in metadata])
    cv = GroupKFold(n_splits=5, shuffle=True, random_state=42)
    fold = dict(train=np.arange(352), inner=list(cv.split(x, groups=groups)))
    protected.extend((Path(__file__), root/'tactisense/ml/prototype_selected_model.py'))
    hashes = {str(p.relative_to(root)): sha(p) for p in protected}
    signature = runtime_signature()
    output.mkdir(parents=True, exist_ok=True)
    files, settings, logs, errors = {}, [], [], {}
    with threadpool_limits(limits=1):
        for di, dimension in enumerate(DIMENSIONS):
            best, scores, audit = tune('svr', GRIDS['svr'], x, y[:, di], groups, fold)
            if best is None or any(row['reason'] for row in audit):
                raise ValueError('Full-data grouped SVR tuning failed; no hidden model fallback')
            params = GRIDS['svr'][best['candidate_index']]
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                fitted = estimator('svr', params).fit(x, y[:, di])
            if any(issubclass(w.category, ConvergenceWarning) for w in caught):
                raise ValueError('Final SVR fitting issued a convergence warning')
            arrays = export_estimator(fitted, 'svr')
            validate_arrays(arrays, 'svr')
            expected, predicted = fitted.predict(x), predict_numeric(arrays, 'svr', x)
            np.testing.assert_allclose(predicted, expected, rtol=1e-9, atol=1e-9)
            probe = np.random.default_rng(42+di).normal(size=(12, 140))*x.std(axis=0)+x.mean(axis=0)
            np.testing.assert_allclose(predict_numeric(arrays, 'svr', probe), fitted.predict(probe), rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose(arrays['means'], x.mean(axis=0), rtol=1e-12, atol=1e-14)
            filename = dimension+'.npz'
            np.savez_compressed(output/filename, **arrays)
            files[filename] = sha(output/filename)
            settings.append(dict(dimension=dimension, model='svr', parameters=params,
                                 candidate_scores=scores, inner_participant_mae=best['inner_participant_mae']))
            logs.extend(dict(dimension=dimension, **row) for row in audit)
            logs.append(dict(dimension=dimension, model='svr', stage='full_data_fit', n_train=352,
                             scaler_mean_sha256=array_hash(arrays['means']),
                             scaler_variance_sha256=array_hash(fitted.steps[0][1].var_)))
            errors[dimension] = float(np.max(np.abs(predicted-expected)))
            print(f'Prepared ocular SVR: {dimension}; numeric export verified', flush=True)
    np.savez_compressed(output/'ranges.npz', minimum=x.min(axis=0), maximum=x.max(axis=0))
    files['ranges.npz'] = sha(output/'ranges.npz')
    (output/'tuning_audit.json').write_text(json.dumps(logs, indent=2)+'\n', encoding='utf-8')
    files['tuning_audit.json'] = sha(output/'tuning_audit.json')
    source_paths = dict(feature_source=feature_path,
                        preprocessing_audit_source=prep/'trial_audit_private.json',
                        comparison_summary_source=summary_path)
    manifest = dict(schema_version=4, model_family='ocular_svr', model_by_target=SVR_ONLY_BY_TARGET,
                    post_hoc_selection=True, selection_note=OCULAR_SVR_NOTE,
                    created_utc=datetime.now(timezone.utc).isoformat(), targets=list(DIMENSIONS),
                    features=columns, feature_config=CONFIG, training_trials=352, training_participants=22,
                    training_source_sha256=sorted({r['source_sha256'] for r in metadata}),
                    dataset_summary_sha256=sha(dataset_path), comparison_summary_sha256=sha(summary_path),
                    comparison_output_sha256={name: summary['output_sha256'][name] for name in
                                              ('predictions_private.csv', 'performance_summary.csv')},
                    source_files={key: dict(path=path.relative_to(root).as_posix(), sha256=sha(path))
                                  for key, path in source_paths.items()},
                    preprocessing_id=PROCESSING_ID, preprocessing_spec=preprocessing_spec(),
                    runtime_signature=signature, artifact_free_certification=False,
                    settings=settings, files_sha256=files, numeric_max_abs_error=errors,
                    tuning_folds=[dict(train_trial_ids=[metadata[i]['trial_id'] for i in a],
                                       validation_trial_ids=[metadata[i]['trial_id'] for i in b]) for a, b in fold['inner']],
                    protected_inputs_sha256=hashes, code_sha256=sha(Path(__file__)),
                    limitation=LIMITATION, predictions_clipped=False,
                    selection='User-approved uniform SVR after three-family ocular-branch comparison; full-data tuning uses participant groups only',
                    evaluation='Saved ocular-branch fixed-family nested LOSO predictions; not full-data fit errors or independent validation of post-hoc family choice')
    (output/'model_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    bundle = SelectedBundle(output)
    if bundle.predict(x).shape != (352, 6):
        raise ValueError('Unexpected final prediction dimensions')
    if hashes != {str(p.relative_to(root)): sha(p) for p in protected} or signature != runtime_signature():
        raise ValueError('Protected source/model data or preprocessing code changed during training')
    print('Verified ocular SVR application bundle: '+bundle.model_id, flush=True)
    return bundle.model_id


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args(argv)
    train(args.output)


if __name__ == '__main__':
    main()
