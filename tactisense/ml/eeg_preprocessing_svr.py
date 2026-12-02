"""Matched exploratory nested-LOSO SVR evaluation of frozen preprocessing branches."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path

import numpy as np

from tactisense.paths import ROOT
from tactisense.features.eeg_features import FEATURES
from tactisense.ingestion.eeg_audit import read_csv, write_csv
from tactisense.ingestion.questionnaires import DIMENSIONS
from tactisense.analysis.eeg_mixed_models import load_inputs
from tactisense.analysis.eeg_rating_associations import align_ratings
from tactisense.preprocessing.eeg_all_data import sha
from tactisense.preprocessing.eeg_ica_cleaning import safe_child
from tactisense.preprocessing.eeg_ocular_comparison import BRANCHES
from tactisense.ml.eeg_ml import (
    PLAN as ORIGINAL_PLAN, GRIDS, evaluate_fold, initialize_worker, splits, summarize,
)

MODELS = ('svr', 'dummy_mean', 'dummy_median')


def align_features(ids, rows):
    ids = list(ids)
    lookup = {r['trial_id']: r for r in rows}
    columns = {f'{period}_{f}' for period in ('reference', 'touch', 'delta') for f in FEATURES}
    if (len(set(ids)) != len(ids) or len(lookup) != len(rows) or set(lookup) != set(ids)
            or any(set(row) != {'trial_id', *columns} for row in rows)):
        raise ValueError('Branch features must contain exactly the same unique trials and 420 columns')
    values = {period: np.array([[float(lookup[i][f'{period}_{f}']) for f in FEATURES] for i in ids])
              for period in ('reference', 'touch', 'delta')}
    if any(not np.isfinite(v).all() for v in values.values()):
        raise ValueError('Nonfinite branch features; no imputation/exclusion')
    if not np.array_equal(values['delta'], values['touch']-values['reference']):
        raise ValueError('Delta predictors differ from touch minus reference')
    return values['delta']


def split_records(folds, ids, groups):
    rows = []
    for fold in folds:
        for index in fold['test']:
            rows.append(dict(held_out_participant=fold['participant'], stage='outer_test', inner_fold='',
                             trial_id=str(ids[index]), participant_id=str(groups[index])))
        for si, (a, b) in enumerate(fold['inner']):
            for stage, indices in (('inner_train', a), ('inner_validation', b)):
                rows.extend(dict(held_out_participant=fold['participant'], stage=stage, inner_fold=str(si),
                                 trial_id=str(ids[i]), participant_id=str(groups[i])) for i in indices)
    return rows


def evaluate_branch(branch, dimension, y, x, groups, ids, fold):
    result = evaluate_fold(dimension, y, x, groups, ids, fold,
                           {'svr': GRIDS['svr']}, models=MODELS)
    return dict(branch=branch, **result)


def paired_rows(metric_rows):
    lookup = {(r['branch'], r['dimension'], r['participant_id'], r['model']): r for r in metric_rows}
    dimensions = sorted({r['dimension'] for r in metric_rows})
    people = sorted({r['participant_id'] for r in metric_rows})
    rows = []
    for dimension in dimensions:
        for person in people:
            for candidate, control, baseline in (
                ('car_only', 'filter_only', 'svr'), ('ocular_only', 'filter_only', 'svr'),
                ('ocular_only', 'car_only', 'svr'),
                *((branch, branch, model) for branch in BRANCHES for model in ('dummy_mean', 'dummy_median')),
            ):
                a = lookup[candidate, dimension, person, 'svr']
                b = lookup[control, dimension, person, baseline]
                complete = a['status'] == b['status'] == 'predicted'
                rows.append(dict(dimension=dimension, participant_id=person, candidate=candidate,
                                 control=control, control_model=baseline,
                                 mae_difference=a['mae']-b['mae'] if complete else '',
                                 rmse_difference=a['rmse']-b['rmse'] if complete else ''))
    return rows


def verify_original(predictions, original):
    expected = {(r['dimension'], r['model'], r['trial_id']): r
                for r in original if r['model'] in MODELS}
    actual = {(r['dimension'], r['model'], r['trial_id']): r
              for r in predictions if r['branch'] == 'filter_only'}
    if len(actual) != 6336 or set(actual) != set(expected):
        raise ValueError('Original-evaluation prediction coverage differs')
    discrepancy = 0.
    for key, row in actual.items():
        if row['prediction'] == '' or expected[key]['prediction'] == '':
            raise ValueError('Original-evaluation reproduction has a failed prediction')
        if float(row['actual']) != float(expected[key]['actual']):
            raise ValueError('Original-evaluation targets differ')
        difference = abs(float(row['prediction'])-float(expected[key]['prediction']))
        discrepancy = max(discrepancy, difference)
    if discrepancy > 1e-10:
        raise ValueError('Filter-only predictions did not reproduce original evaluation')
    return discrepancy


def run(root, preprocessing, output, workers=4):
    root, preprocessing, output = map(lambda p: Path(p).resolve(), (root, preprocessing, output))
    if output.parent != root/'data/derived' or workers not in range(1, 5):
        raise ValueError('Use a fresh direct child of data/derived and 1-4 workers')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output is nonempty; no overwrite or automatic resume')
    if preprocessing.parent != root/'data/derived' or preprocessing == output:
        raise ValueError('Expected a separate local preprocessing run')
    prep_summary_path = preprocessing/'comparison_summary.json'
    prep_summary = json.loads(prep_summary_path.read_text(encoding='utf-8'))
    prep_plan = json.loads((preprocessing/'comparison_plan.json').read_text(encoding='utf-8'))
    if (prep_summary['status'] != 'complete_exploratory_not_promoted'
            or prep_summary['trials'] != 352 or prep_summary['excluded_trials'] != 0
            or prep_plan['removable_labels'] != ['eye blink'] or prep_plan['profile'] != 'rank'):
        raise ValueError('Expected the complete fixed ocular-only experiment')
    protected = [prep_summary_path]
    for name, digest in prep_summary['output_sha256'].items():
        path = safe_child(preprocessing, name)
        if sha(path) != digest:
            raise ValueError('Preprocessing output checksum mismatch')
        protected.append(path)
    for name, digest in prep_plan['protected_inputs_sha256'].items():
        path = safe_child(root, name)
        if sha(path) != digest:
            raise ValueError('Protected preprocessing source/code changed')
        protected.append(path)
    active = root/'data/derived/ACTIVE_ANALYSIS.json'
    metadata, original_x, columns, dataset_path = load_inputs(active)
    dataset = json.loads(dataset_path.read_text(encoding='utf-8'))
    for name, digest in dataset['output_sha256'].items():
        path = safe_child(dataset_path.parent, name)
        if sha(path) != digest:
            raise ValueError('Frozen dataset output checksum mismatch')
        protected.append(path)
    ratings = align_ratings(metadata, read_csv(dataset_path.parent/'targets_private.csv'))
    groups = np.array([r['participant_id'] for r in metadata])
    ids = np.array([r['trial_id'] for r in metadata])
    matrices = {branch: align_features(ids, read_csv(preprocessing/f'{branch}_features_private.csv'))
                for branch in BRANCHES}
    if not np.array_equal(matrices['filter_only'], original_x):
        raise ValueError('Filter-only matrix differs from original 140 predictors')
    folds = splits(groups)
    split_rows = split_records(folds, ids, groups)
    original = root/'data/derived/ml_all_data_v1'
    original_summary_path = original/'ml_summary.json'
    old_summary = json.loads(original_summary_path.read_text(encoding='utf-8'))
    protected.extend((original_summary_path, dataset_path, active))
    for name, digest in old_summary['output_sha256'].items():
        path = safe_child(original, name)
        if sha(path) != digest:
            raise ValueError('Original ML output checksum mismatch')
        protected.append(path)
    if split_rows != read_csv(original/'splits_private.csv'):
        raise ValueError('Nested splits differ from original evaluation')
    protected.extend((Path(__file__), root/'tactisense/ml/eeg_ml.py'))
    protected_hashes = {str(p.relative_to(root)): sha(p) for p in protected}
    plan = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                status='exploratory_same_cohort_comparison_not_preregistered',
                branches=list(BRANCHES), models=list(MODELS), grids={'svr': GRIDS['svr']},
                targets=list(DIMENSIONS), predictor_columns=columns, trials=352, participants=22,
                outer=ORIGINAL_PLAN['outer'], inner=ORIGINAL_PLAN['inner'],
                selection=ORIGINAL_PLAN['selection'], tie_break=ORIGINAL_PLAN['tie_break'],
                scaling='StandardScaler fitted only on each inner/outer training subset; audited means/variances',
                preprocessing='Frozen per-recording, label-blind features; all trials and all CAR fallbacks retained',
                predictions='Continuous, unrounded and unclipped; original 0-5 ratings unchanged',
                comparison='Fixed branches evaluated separately; no outer-test-based branch adoption',
                uncertainty='Descriptive paired participant errors, not independent confirmation or significance tests',
                limitations='Policy informed by pilot from same cohort; 22 participants, same eight objects, no artifact truth or external validation',
                protected_inputs_sha256=protected_hashes, workers=workers, blas_threads=1,
                software={k: importlib.metadata.version(k) for k in ('numpy', 'scipy', 'scikit-learn')},
                excluded_trials=0, active_pointer_changed=False, app_changed=False)
    output.mkdir(parents=True, exist_ok=True)
    (output/'folds').mkdir()
    plan_path = output/'svr_plan.json'
    plan_path.write_text(json.dumps(plan, indent=2)+'\n', encoding='utf-8')
    write_csv(output/'splits_private.csv', split_rows, list(split_rows[0]))
    plan_hash, split_hash = sha(plan_path), sha(output/'splits_private.csv')
    results = []
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker) as pool:
        futures = [pool.submit(evaluate_branch, branch, d, ratings[:, di], matrices[branch], groups, ids, fold)
                   for branch in BRANCHES for di, d in enumerate(DIMENSIONS) for fold in folds]
        for future in as_completed(futures):
            result = future.result()
            result['plan_sha256'] = plan_hash
            path = output/'folds'/f"{result['branch']}_{result['dimension']}_{result['participant']}.json"
            path.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
            results.append(result)
            print(f"Matched SVR {len(results)}/396 | {result['branch']} | {result['dimension']} | {result['participant']}", flush=True)
    results.sort(key=lambda r: (BRANCHES.index(r['branch']), list(DIMENSIONS).index(r['dimension']), r['participant']))
    tables = {key+'_private.csv': [dict(branch=r['branch'], dimension=r['dimension'],
                                      participant_id=r['participant'], **row)
                                  for r in results for row in r[key]]
              for key in ('predictions', 'candidate_scores', 'fit_audit', 'selected', 'participant_metrics')}
    metric_rows = tables['participant_metrics_private.csv']
    tables['performance_summary.csv'] = [dict(branch=branch, **r) for branch in BRANCHES
                                         for r in summarize([r for r in metric_rows if r['branch'] == branch],
                                                            list(DIMENSIONS), 22, models=MODELS)]
    tables['paired_comparisons_private.csv'] = paired_rows(metric_rows)
    for name, rows in tables.items():
        write_csv(output/name, rows, list(rows[0]))
    failures = sum(r['status'] == 'failed' for r in tables['selected_private.csv'])
    discrepancy = None
    if not failures:
        discrepancy = verify_original(tables['predictions_private.csv'], read_csv(original/'predictions_private.csv'))
    if (protected_hashes != {str(p.relative_to(root)): sha(p) for p in protected}
            or sha(plan_path) != plan_hash or sha(output/'splits_private.csv') != split_hash):
        raise ValueError('Protected inputs or frozen plan/splits changed')
    report = ['# Matched preprocessing comparison: SVR', '',
              'Exploratory reuse of the same 22 participants and 352 trials; no active-model replacement.', '',
              '## Mean participant prediction error (0-5 rating points)', '',
              'Lower MAE is better. MAE 1 means an average error of one rating point. '
              'Dummy methods ignore EEG and use training-set ratings only.', '',
              '| Rating | Filter SVR | CAR SVR | Ocular SVR | Dummy mean | Dummy median |',
              '|---|---:|---:|---:|---:|---:|']
    lookup = {(r['branch'], r['dimension'], r['model']): r for r in tables['performance_summary.csv']}
    for d in DIMENSIONS:
        values = [lookup[b, d, 'svr']['mae_mean'] for b in BRANCHES]
        values += [lookup['filter_only', d, m]['mae_mean'] for m in ('dummy_mean', 'dummy_median')]
        report.append('| '+d+' | '+' | '.join('N/A' if v == '' else f'{v:.4f}' for v in values)+' |')
    report.extend(['', '## Evaluation safeguards', '',
                   'All three branches use exactly the original outer LOSO and inner five participant-group folds '
                   '(shuffle seed 42), the same 36 SVR candidates and all 140 EEG deltas. '
                   'Scalers use only training subsets. Neither participant/object identity nor other ratings enter X. '
                   'Hyperparameters are chosen using inner participant-balanced MAE, never test ratings.',
                   'All 352 trials are retained, including the 18 guarded CAR fallbacks in the ocular branch. '
                   'Per-record ICA is outcome-blind; no participants are pooled during preprocessing. '
                   'This offline whole-record evaluation is not real-time prediction.',
                   f'Failed outer models: {failures}. Invalid candidates: '
                   f"{sum(bool(r['reason']) for r in tables['candidate_scores_private.csv'])}.",
                   f'Original filter-only prediction replay maximum discrepancy: {discrepancy} rating points.', '',
                   '## Interpretation', '',
                   'Comparisons are descriptive. Selecting the lowest outer error now is not independent '
                   'validation of a winning preprocessing method. The ocular policy was informed by this same '
                   'cohort, and automated eye labels are not artifact ground truth. Better prediction would not '
                   'prove cleaner neural signals; no improvement would not prove artifact processing was useless.',
                   'MAE/RMSE/R2 and Spearman are regression measures. Classification accuracy, precision, recall '
                   'and F1 are not appropriate for these continuous predictions. Undefined R2/correlations and '
                   'failed fits remain explicit; incomplete summaries never average only successful people.',
                   'Current Streamlit, saved deployment models, active analysis and original research results '
                   'are unchanged. No final deployment model is trained by this command.', '',
                   '- [Performance summary including RMSE/R2/Spearman](performance_summary.csv)',
                   '- [All held-out predictions](predictions_private.csv)',
                   '- [Paired participant error differences; negative favours candidate](paired_comparisons_private.csv)',
                   '- [All candidate scores](candidate_scores_private.csv)',
                   '- [Training-only scaler and fit audit](fit_audit_private.csv)',
                   '- [Selected parameters](selected_private.csv)',
                   '- [Frozen plan](svr_plan.json)', '- [Identical original nested splits](splits_private.csv)', '',
                   'Private participant-level outputs; excluded from public GitHub distribution.'])
    (output/'SVR_COMPARISON_REPORT.md').write_text('\n'.join(report)+'\n', encoding='utf-8')
    summary = dict(status='complete_exploratory_not_promoted' if not failures else 'incomplete_explicit_failures',
                   trials_per_branch=352, participants=22, targets=6, branches=list(BRANCHES),
                   outer_branch_target_folds=len(results), models_per_fold=3, failed_outer_models=failures,
                   invalid_candidates=sum(bool(r['reason']) for r in tables['candidate_scores_private.csv']),
                   original_prediction_max_abs_difference=discrepancy,
                   excluded_trials=0, protected_inputs_unchanged=True, active_pointer_changed=False,
                   app_changed=False, deployment_model_trained=False,
                   plan_sha256=plan_hash, split_sha256=split_hash,
                   output_sha256={p.relative_to(output).as_posix(): sha(p) for p in output.rglob('*') if p.is_file()})
    (output/'svr_summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--preprocessing', type=Path, default=ROOT/'data/derived/ocular_only_comparison_v1')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args(argv)
    run(args.root, args.preprocessing, args.output, args.workers)


if __name__ == '__main__':
    main()
