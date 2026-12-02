"""Recompute all study EDFs through the application's ocular feature extractor."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from tactisense.paths import ROOT
from tactisense.app.prototype_app import Prototype, extract
from tactisense.ml.prototype_selected_model import DEFAULT_MODEL
from tactisense.ml.prototype_ocular_model import PROCESSING_ID
from tactisense.preprocessing.eeg_all_data import sha
from tactisense.preprocessing.eeg_ica_cleaning import safe_child


def verify_one(task):
    row, expected, expected_status = task
    path = safe_child(ROOT/'data/raw_eeg', row['timing']['source_file'])
    if sha(path) != row['source_sha256']:
        raise ValueError('Raw example checksum differs')
    timing = {k: (int(row[k]) if k.endswith('_sample') else float(row['timing'][k]))
              for k in ('reference_start_sample', 'touch_start_sample', 'touch_end_sample',
                        'reference_start_seconds', 'touch_start_seconds', 'touch_end_seconds')}
    with threadpool_limits(limits=1):
        actual, _, signal = extract(path, timing, preprocessing=PROCESSING_ID)
    error = float(np.max(np.abs(actual-np.asarray(expected))))
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
    processing = signal['preprocessing']
    if processing['status'] != expected_status:
        raise ValueError('Runtime status differs from the frozen preprocessing branch')
    return dict(trial_id=row['trial_id'], status=processing['status'],
                max_feature_abs_error=error, applied_components=processing['applied_components'])


def run(output, workers=4):
    output = Path(output).resolve()
    if output.parent != ROOT/'data/derived' or workers not in range(1, 5):
        raise ValueError('Use a fresh direct child of data/derived and 1-4 workers')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output is nonempty; previous validation results are not overwritten')
    engine = Prototype(DEFAULT_MODEL)
    if engine.bundle.manifest.get('model_family') != 'ocular_svr':
        raise ValueError('Expected the current uniform ocular-SVR bundle')
    manifest = engine.bundle.manifest
    protected = {name: digest for name, digest in manifest['protected_inputs_sha256'].items()}
    protected.update({str((DEFAULT_MODEL/name).relative_to(ROOT)): digest
                      for name, digest in manifest['files_sha256'].items()})
    protected[str((DEFAULT_MODEL/'model_manifest.json').relative_to(ROOT))] = sha(DEFAULT_MODEL/'model_manifest.json')
    protected[str(Path(__file__).resolve().relative_to(ROOT))] = sha(Path(__file__))
    protected['tactisense/app/prototype_app.py'] = sha(ROOT/'tactisense/app/prototype_app.py')
    protected['tactisense/app/streamlit_app.py'] = sha(ROOT/'tactisense/app/streamlit_app.py')
    for name, digest in protected.items():
        if sha(safe_child(ROOT, name)) != digest:
            raise ValueError('Protected input/code checksum differs before validation')
    records = [row for group in engine.known.values() for row in group]
    if len(records) != 352 or len({r['trial_id'] for r in records}) != 352:
        raise ValueError('Expected every study trial exactly once')
    output.mkdir(parents=True, exist_ok=True)
    plan = dict(model_id=engine.bundle.model_id, trials=352, workers=workers,
                preprocessing_id=PROCESSING_ID, protected_inputs_sha256=protected)
    (output/'validation_plan.json').write_text(json.dumps(plan, indent=2)+'\n', encoding='utf-8')
    rows, failures = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(verify_one, (row,
                    [float(engine.features[row['trial_id']][f]) for f in manifest['features']],
                    engine.processing_audit[row['trial_id']]['status'])): row for row in records}
        for future in as_completed(jobs):
            row = jobs[future]
            try:
                rows.append(future.result())
            except Exception as error:
                failures.append(dict(trial_id=row['trial_id'], reason=f'{type(error).__name__}: {error}'))
            print(f'Application pipeline parity {len(rows)+len(failures)}/352', flush=True)
    unchanged = all(sha(safe_child(ROOT, name)) == digest for name, digest in protected.items())
    report = dict(status='passed' if unchanged and not failures and len(rows) == 352 else 'failed',
                  model_id=engine.bundle.model_id, expected_trials=352, verified_trials=len(rows),
                  max_feature_abs_error=max((r['max_feature_abs_error'] for r in rows), default=None),
                  status_counts=dict(Counter(r['status'] for r in rows)), failures=failures,
                  protected_inputs_unchanged=unchanged, excluded_trials=0,
                  scientific_artifact_validation=False, new_independent_ml_evaluation=False)
    (output/'trial_validation_private.json').write_text(json.dumps(sorted(rows, key=lambda r: r['trial_id']), indent=2)+'\n', encoding='utf-8')
    (output/'validation_summary.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)
    if report['status'] != 'passed':
        raise ValueError('Application/preprocessing parity validation failed; no silent omission')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.workers)
