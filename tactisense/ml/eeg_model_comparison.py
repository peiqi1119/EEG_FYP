"""Three-family nested-LOSO comparison on the fixed ocular-only feature branch."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path

import numpy as np

from tactisense.paths import ROOT
from tactisense.ingestion.eeg_audit import read_csv, write_csv
from tactisense.ingestion.questionnaires import DIMENSIONS
from tactisense.analysis.eeg_mixed_models import load_inputs
from tactisense.analysis.eeg_rating_associations import align_ratings
from tactisense.preprocessing.eeg_all_data import sha
from tactisense.preprocessing.eeg_ica_cleaning import safe_child
from tactisense.ml.eeg_preprocessing_svr import align_features, split_records
from tactisense.ml.eeg_ml import (
    GRIDS, MODELS as BASE_MODELS, PLAN as BASE_PLAN,
    evaluate_fold, initialize_worker, splits, summarize,
)

FAMILIES = ('ridge', 'svr', 'random_forest')
OUTPUT_MODELS = (*BASE_MODELS, 'inner_selected')
TABLE_KEYS = ('predictions', 'candidate_scores', 'fit_audit', 'selected', 'participant_metrics')


def verify_feature_source(root, path, recorded):
    """Compare resolved paths, not Windows-native versus POSIX key spellings."""
    canonical = {safe_child(root, name): digest for name, digest in recorded.items()}
    if canonical.get(path.resolve()) != sha(path):
        raise ValueError('Cached SVR used a different ocular feature source')


def combine_results(fresh, cached):
    """Reuse hash-verified SVR/dummy fits, never substitute a different fold/branch."""
    if (cached.get('branch') != 'ocular_only' or
            any(fresh[k] != cached[k] for k in ('dimension', 'participant'))):
        raise ValueError('Cached result belongs to a different branch/target/participant')
    result = {k: fresh[k] for k in ('dimension', 'participant')}
    for source, expected in ((fresh, {'ridge', 'random_forest'}),
                             (cached, {'svr', 'dummy_mean', 'dummy_median'})):
        if len(source['selected']) != len(expected) or {r['model'] for r in source['selected']} != expected:
            raise ValueError('Unexpected cached/fresh model coverage')
        truth = None
        for model in expected:
            rows = [r for r in source['predictions'] if r['model'] == model]
            actual = {r['trial_id']: r['actual'] for r in rows}
            if len(rows) != len(actual) or not rows:
                raise ValueError('Missing/duplicate held-out predictions')
            if truth is not None and actual != truth:
                raise ValueError('Model target/trial coverage differs')
            truth = actual
        if source is fresh:
            fresh_truth = truth
        elif truth != fresh_truth:
            raise ValueError('Cached targets/trials differ from fresh held-out set')
    for key in TABLE_KEYS:
        result[key] = [dict(row) for model in BASE_MODELS
                       for source in (fresh, cached) for row in source[key] if row['model'] == model]
    return result


def add_inner_selection(result):
    """Evaluate family selection using training-only inner errors, not outer scores."""
    candidates = [r for r in result['selected'] if r['model'] in FAMILIES
                  and r['inner_participant_mae'] != '']
    if not candidates:
        raise ValueError('No family has a valid inner score; cannot form selection policy')
    best = min(candidates, key=lambda r: (r['inner_participant_mae'], FAMILIES.index(r['model'])))
    family = best['model']
    for key in ('predictions', 'selected', 'participant_metrics'):
        copies = [dict(row, model='inner_selected', source_model=family)
                  for row in result[key] if row['model'] == family]
        result[key] = [dict(row, source_model=row['model']) for row in result[key]]+copies
    result['inner_selected_family'] = family
    return result


def evaluate_task(dimension, y, x, groups, ids, fold, cached):
    fresh = evaluate_fold(dimension, y, x, groups, ids, fold, GRIDS,
                          models=('ridge', 'random_forest'))
    return add_inner_selection(combine_results(fresh, cached))


def choose_models(performance, dimensions):
    """Descriptive outer-score ranking; this does not validate the selected winner."""
    lookup = {(r['dimension'], r['model']): r for r in performance}
    ranking = []
    for family in FAMILIES:
        rows = [lookup[d, family] for d in dimensions]
        complete = all(r['status'] == 'complete' and r['mae_mean'] != '' for r in rows)
        ranking.append(dict(model=family, status='complete' if complete else 'incomplete',
                            macro_mae=float(np.mean([r['mae_mean'] for r in rows])) if complete else '',
                            macro_rmse=float(np.mean([r['rmse_mean'] for r in rows])) if complete else ''))
    # Do not choose from partial-coverage or reduced-family comparisons.
    complete = all(r['status'] == 'complete' for r in ranking)
    best = min(ranking, key=lambda r: (r['macro_mae'], FAMILIES.index(r['model'])))['model'] if complete else None
    targets = {d: min(FAMILIES, key=lambda m: (lookup[d, m]['mae_mean'], FAMILIES.index(m)))
               for d in dimensions} if complete else {}
    return dict(status='descriptive_selection_not_independently_validated' if complete else 'incomplete_no_selection',
                recommended_single_family=best, per_target_families=targets, ranking=ranking,
                rule='Lowest equal-target mean of six participant-balanced outer MAEs; exact ties use Ridge/SVR/forest order',
                selection_optimism='Winner chosen after outer results; its displayed error is not an independent estimate of this final choice',
                separate_validated_algorithm='inner_selected uses only inner training scores to choose a family per target/fold',
                app_changed=False, deployment_model_trained=False)


def run(root, source, output, workers=4):
    root, source, output = (Path(p).resolve() for p in (root, source, output))
    derived = root/'data/derived'
    if output.parent != derived or source.parent != derived or source == output or workers not in range(1, 5):
        raise ValueError('Use distinct local derived folders and 1-4 workers')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output is nonempty; no overwrite or automatic resume')
    summary_path = source/'svr_summary.json'
    source_summary = json.loads(summary_path.read_text(encoding='utf-8'))
    source_plan = json.loads((source/'svr_plan.json').read_text(encoding='utf-8'))
    if source_summary['status'] != 'complete_exploratory_not_promoted' or source_summary['failed_outer_models']:
        raise ValueError('Need a complete original matched SVR comparison')
    protected = [summary_path]
    for name, digest in source_summary['output_sha256'].items():
        path = safe_child(source, name)
        if sha(path) != digest:
            raise ValueError('Cached SVR output checksum mismatch')
        protected.append(path)
    for name, digest in source_plan['protected_inputs_sha256'].items():
        path = safe_child(root, name)
        if sha(path) != digest:
            raise ValueError('Protected dataset/preprocessing/model/code changed')
        protected.append(path)
    active = derived/'ACTIVE_ANALYSIS.json'
    metadata, _, columns, dataset_path = load_inputs(active)
    ratings = align_ratings(metadata, read_csv(dataset_path.parent/'targets_private.csv'))
    groups = np.array([r['participant_id'] for r in metadata])
    ids = np.array([r['trial_id'] for r in metadata])
    prep = derived/'ocular_only_comparison_v1'
    feature_path = prep/'ocular_only_features_private.csv'
    verify_feature_source(root, feature_path, source_plan['protected_inputs_sha256'])
    x = align_features(ids, read_csv(feature_path))
    folds = splits(groups)
    split_rows = split_records(folds, ids, groups)
    if split_rows != read_csv(source/'splits_private.csv'):
        raise ValueError('Participant folds differ from cached SVR evaluation')
    if source_plan['grids']['svr'] != GRIDS['svr']:
        raise ValueError('SVR grid differs from original evaluation')
    cached = {}
    for d in DIMENSIONS:
        for fold in folds:
            path = source/'folds'/f"ocular_only_{d}_{fold['participant']}.json"
            row = json.loads(path.read_text(encoding='utf-8'))
            cached[d, fold['participant']] = row
    protected.extend((Path(__file__), root/'tactisense/ml/eeg_ml.py',
                      root/'tactisense/ml/eeg_preprocessing_svr.py'))
    hashes = {str(p.relative_to(root)): sha(p) for p in protected}
    plan = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                status='exploratory_same_cohort_model_comparison_not_preregistered',
                branch='ocular_only', families=list(FAMILIES), benchmarks=['dummy_mean', 'dummy_median'],
                targets=list(DIMENSIONS), predictors=columns, trials=352, participants=22,
                outer=BASE_PLAN['outer'], inner=BASE_PLAN['inner'], grids=GRIDS,
                random_forest=BASE_PLAN['random_forest'], scaling=BASE_PLAN['scaling'],
                hyperparameter_selection=BASE_PLAN['selection'], predictions=BASE_PLAN['predictions'],
                family_selection='inner_selected: choose among the three families by their best inner participant-balanced MAE; ties Ridge/SVR/forest; no outer-outcome selection',
                final_recommendation='Descriptive single family: lowest equal-target mean of six outer participant-balanced MAEs; also list per-target winners; ties Ridge/SVR/forest',
                missing='No recommendation unless all three families have complete six-target participant coverage',
                cached_results='Reuse hash-verified ocular-only SVR/dummy fits, predictions, candidate scores and scaler audits; identical folds/targets/features',
                fresh_fits=['ridge', 'random_forest'], excluded_trials=0,
                limitations='Same inspected cohort and same objects; candidate ocular labels not independent artifact truth; final outer-ranked winner is not independently validated',
                protected_inputs_sha256=hashes, workers=workers, blas_threads=1,
                software={k: importlib.metadata.version(k) for k in ('numpy', 'scipy', 'scikit-learn')},
                app_changed=False, active_pointer_changed=False, deployment_model_trained=False)
    output.mkdir(parents=True, exist_ok=True)
    (output/'folds').mkdir()
    plan_path = output/'model_comparison_plan.json'
    plan_path.write_text(json.dumps(plan, indent=2)+'\n', encoding='utf-8')
    write_csv(output/'splits_private.csv', split_rows, list(split_rows[0]))
    plan_hash, split_hash = sha(plan_path), sha(output/'splits_private.csv')
    results = []
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker) as pool:
        futures = [pool.submit(evaluate_task, d, ratings[:, di], x, groups, ids, fold,
                               cached[d, fold['participant']]) for di, d in enumerate(DIMENSIONS) for fold in folds]
        for future in as_completed(futures):
            result = future.result()
            result['plan_sha256'] = plan_hash
            (output/'folds'/f"{result['dimension']}_{result['participant']}.json").write_text(
                json.dumps(result, indent=2)+'\n', encoding='utf-8')
            results.append(result)
            print(f"Three-model comparison {len(results)}/132 | {result['dimension']} | {result['participant']}", flush=True)
    results.sort(key=lambda r: (list(DIMENSIONS).index(r['dimension']), r['participant']))
    tables = {key+'_private.csv': [dict(dimension=r['dimension'], participant_id=r['participant'], **row)
                                  for r in results for row in r[key]] for key in TABLE_KEYS}
    performance = summarize(tables['participant_metrics_private.csv'], list(DIMENSIONS), 22, models=OUTPUT_MODELS)
    tables['performance_summary.csv'] = performance
    selection = choose_models(performance, list(DIMENSIONS))
    (output/'model_selection.json').write_text(json.dumps(selection, indent=2)+'\n', encoding='utf-8')
    tables['family_ranking.csv'] = selection['ranking']
    for name, rows in tables.items():
        write_csv(output/name, rows, list(rows[0]))
    if (hashes != {str(p.relative_to(root)): sha(p) for p in protected}
            or sha(plan_path) != plan_hash or sha(output/'splits_private.csv') != split_hash):
        raise ValueError('Protected inputs or frozen plan/splits changed')
    failures = sum(r['status'] == 'failed' for r in tables['selected_private.csv'] if r['model'] != 'inner_selected')
    lookup = {(r['dimension'], r['model']): r for r in performance}
    lines = ['# Three-model comparison and selection', '',
             'Fixed ocular-only preprocessing branch; all 352 trials and 22 participants retained.',
             'Same original participant-separated outer/inner folds, original grids and training-only scaling.', '',
             '## Mean participant MAE in rating points', '',
             'Lower is better. These are continuous 0-5 ratings, not classification accuracy.', '',
             '| Rating | Ridge | SVR | Random forest | Inner-selected policy | Dummy mean | Dummy median |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for d in DIMENSIONS:
        values = [lookup[d, m]['mae_mean'] for m in (*FAMILIES, 'inner_selected', 'dummy_mean', 'dummy_median')]
        lines.append('| '+d+' | '+' | '.join('N/A' if v == '' else f'{v:.4f}' for v in values)+' |')
    lines.extend(['', '## Selected model', '',
                  f"Recommended single family: {selection['recommended_single_family']}.",
                  'Rule fixed before this run: lowest equal-target mean of six participant-balanced outer MAEs.',
                  f"Per-target descriptive winners: {selection['per_target_families']}.",
                  'The recommendation ranks these three EEG families; it does not guarantee superiority over EEG-free benchmarks.',
                  'These final winners are chosen after viewing outer results. Their displayed errors are descriptive, '
                  'not a new independent test of the final choice. The separately reported inner-selected policy '
                  'chooses family and hyperparameters using only the 21 training participants in each outer fold.', '',
                  '## Audit and limitations', '',
                  'SVR and dummy calculations reuse the exact hash-verified earlier ocular-branch folds; '
                  'Ridge and random forest are newly fitted. No reduction of the original grids or forest tree count.',
                  f'Failed base outer fits: {failures}.',
                  'All 18 guarded CAR fallbacks remain included. No raw data, active analysis, application or saved '
                  'deployment bundle was changed. This command does not train a final deployment model.',
                  'The same cohort has been inspected in earlier experiments. This is not external validation, '
                  'a calibrated confidence estimate, proof of artifact-free EEG, or evidence of causation.', '',
                  '- [Model selection and ranking](model_selection.json)',
                  '- [All target/model metrics and defined counts](performance_summary.csv)',
                  '- [All held-out predictions](predictions_private.csv)',
                  '- [Selected parameters and source families](selected_private.csv)',
                  '- [All candidate scores](candidate_scores_private.csv)',
                  '- [Training-only fit audit](fit_audit_private.csv)',
                  '- [Frozen plan](model_comparison_plan.json)', '',
                  'Private participant-level results; no public GitHub upload.'])
    (output/'MODEL_COMPARISON_REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    summary = dict(status=selection['status'], trials=352, participants=22, targets=6,
                   families=list(FAMILIES), recommended_single_family=selection['recommended_single_family'],
                   per_target_families=selection['per_target_families'], outer_target_folds=len(results),
                   inner_selected_family_counts=dict(Counter(r['inner_selected_family'] for r in results)),
                   failed_base_outer_models=failures,
                   invalid_candidates=sum(bool(r['reason']) for r in tables['candidate_scores_private.csv']),
                   protected_inputs_unchanged=True, excluded_trials=0, app_changed=False,
                   active_pointer_changed=False, deployment_model_trained=False,
                   plan_sha256=plan_hash, split_sha256=split_hash,
                   output_sha256={p.relative_to(output).as_posix(): sha(p) for p in output.rglob('*') if p.is_file()})
    (output/'model_comparison_summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--source', type=Path, default=ROOT/'data/derived/preprocessing_svr_comparison_v1')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args(argv)
    run(args.root, args.source, args.output, args.workers)


if __name__ == '__main__':
    main()
