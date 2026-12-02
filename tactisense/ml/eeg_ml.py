"""Report Section 3.12: nested participant-held-out EEG regression.

Only original EEG deltas enter the estimators. Trial IDs and participant IDs
control joins/splits; neither metadata nor other ratings enter X.
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.stats import spearmanr
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

from tactisense.preprocessing.eeg_all_data import sha
from tactisense.ingestion.eeg_audit import read_csv, write_csv
from tactisense.analysis.eeg_mixed_models import load_inputs
from tactisense.analysis.eeg_rating_associations import align_ratings
from tactisense.ingestion.questionnaires import DIMENSIONS


GRIDS = {
    'ridge': [dict(alpha=a) for a in [.01, .1, 1, 10, 100, 1000]],
    'svr': [dict(C=c, epsilon=e, gamma=g) for c, e, g in
            product([.1, 1, 10, 100], [.1, .2, .5], ['scale', .001, .01])],
    'random_forest': [dict(max_depth=d, min_samples_leaf=l, max_features=f)
                      for d, l, f in product([5, None], [2, 5], ['sqrt', .5])],
}
MODELS = [*GRIDS, 'dummy_mean', 'dummy_median']
PLAN = dict(
    origin='Existing report Sections 3.12.1-3.12.8; fixed before main evaluation, not preregistered',
    predictors='All 140 original EEG touch-minus-reference deltas only; no selection by full-data p-values',
    targets='Six separate original 0-5 ratings, no centering or target scaling',
    outer='Leave one whole participant out, sorted participant ID order',
    inner='GroupKFold(min(5,n_train_people), shuffle=True, random_state=42); same splits for every candidate/model/target',
    selection='Mean of participant MAEs from all inner out-of-fold predictions, equal participant weights',
    tie_break='First candidate in listed report Cartesian-product order, exact ties only',
    grids=GRIDS, seed=42,
    scaling='Ridge/SVR StandardScaler fit independently on each training subset; RF unstandardised',
    random_forest=dict(n_estimators=200, criterion='squared_error', bootstrap=True, random_state=42, n_jobs=1),
    failures='Record every failure; invalid candidate if any inner fold fails; no partial-fold selection. No replacement model for failed outer fits.',
    benchmarks='Training-trial mean and median only, no held-out target or mean',
    predictions='Continuous, unrounded, unclipped; no test-driven grid revision',
    metrics='Equal-participant mean/SD MAE and RMSE; EEG-model R2 and Spearman median/IQR with defined counts',
    undefined='R2 N/A for constant observed or n<2; Spearman N/A if either input constant or n<2; no zero replacement',
    comparisons='Paired participant MAE/RMSE differences versus both dummies, descriptive not inferential',
    exclusions=0, artifact_correction=False,
    limitations='Filter-only EEG, unresolved artifacts, 22 independent participants, same eight objects, no unfamiliar-object or external-population validation',
)


def initialize_worker():
    # Separate processes isolate warning capture and limit BLAS oversubscription.
    global _WORKER_THREAD_LIMIT
    _WORKER_THREAD_LIMIT = threadpool_limits(limits=1)


def array_hash(values):
    return sha256(np.asarray(values, dtype='<f8').tobytes()).hexdigest()


def splits(groups):
    groups = np.asarray(groups)
    people = np.unique(groups)
    if len(people) < 3:
        raise ValueError('Need at least three participants for nested LOSO')
    result = []
    for person in people:
        train = np.flatnonzero(groups != person); test = np.flatnonzero(groups == person)
        train_people = set(groups[train])
        if len(train_people) < 2:
            raise ValueError('Insufficient inner training participants')
        cv = GroupKFold(n_splits=min(5, len(train_people)), shuffle=True, random_state=42)
        inner = [(train[a], train[b]) for a, b in cv.split(np.zeros(len(train)), groups=groups[train])]
        seen = []
        for a, b in inner:
            if set(groups[a]) & set(groups[b]) or set(groups[a]) & {person} or set(groups[b]) & {person}:
                raise ValueError('Participant leakage in split')
            seen.extend(b.tolist())
        if sorted(seen) != train.tolist() or set(groups[test]) != {person}:
            raise ValueError('Incomplete inner OOF partition')
        result.append(dict(participant=str(person), train=train, test=test, inner=inner))
    return result


def estimator(model, params):
    if model == 'ridge':
        return make_pipeline(StandardScaler(), Ridge(**params))
    if model == 'svr':
        return make_pipeline(StandardScaler(), SVR(kernel='rbf', **params))
    if model == 'random_forest':
        return RandomForestRegressor(**PLAN['random_forest'], **params)
    if model in ('dummy_mean', 'dummy_median'):
        return DummyRegressor(strategy=model.removeprefix('dummy_'))
    raise ValueError('Unknown model')


def predict_fit(model, params, xtrain, ytrain, xtest):
    fitted = estimator(model, params)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fitted.fit(xtrain, ytrain)
        predicted = np.asarray(fitted.predict(xtest))
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        raise ValueError('Estimator convergence warning')
    if predicted.shape != (len(xtest),) or not np.isfinite(predicted).all():
        raise ValueError('Invalid predictions; no silent omission')
    audit = dict(n_train=len(xtrain), scaler_mean_sha256='', scaler_variance_sha256='',
                 warnings=' | '.join(dict.fromkeys(str(w.message) for w in caught)))
    if model in ('ridge', 'svr'):
        scaler = fitted.steps[0][1]
        if scaler.n_samples_seen_ != len(xtrain):
            raise ValueError('Scaler training count mismatch')
        np.testing.assert_allclose(scaler.mean_, np.mean(xtrain, axis=0), rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(scaler.var_, np.var(xtrain, axis=0), rtol=1e-12, atol=1e-14)
        audit.update(scaler_mean_sha256=array_hash(scaler.mean_), scaler_variance_sha256=array_hash(scaler.var_))
    return predicted, audit


def balanced_mae(actual, predicted, groups):
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError('Incomplete OOF predictions')
    return float(np.mean([np.mean(np.abs(actual[groups == p] - predicted[groups == p])) for p in np.unique(groups)]))


def tune(model, candidates, x, y, groups, fold):
    scores = []; logs = []
    for ci, params in enumerate(candidates):
        oof = np.full(len(y), np.nan); reason = ''
        for si, (a, b) in enumerate(fold['inner']):
            log = dict(model=model, candidate_index=ci, inner_fold=si, stage='inner',
                       n_train=len(a), n_validation=len(b), scaler_mean_sha256='', scaler_variance_sha256='', warnings='', reason='')
            try:
                prediction, audit = predict_fit(model, params, x[a], y[a], x[b])
                oof[b] = prediction; log.update(audit)
            except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError, AssertionError) as error:
                log['reason'] = f'{type(error).__name__}: {error}'
                reason = 'One or more inner fits failed'
            logs.append(log)
        score = '' if reason else balanced_mae(y[fold['train']], oof[fold['train']], groups[fold['train']])
        scores.append(dict(model=model, candidate_index=ci, parameters=json.dumps(params),
                           inner_participant_mae=score, reason=reason, selected=False))
    valid = [r for r in scores if r['inner_participant_mae'] != '']
    if not valid:
        return None, scores, logs
    best = min(valid, key=lambda r: r['inner_participant_mae'])
    best['selected'] = True
    return best, scores, logs


def metrics(actual, predicted, eeg_model=True):
    y = np.asarray(actual); p = np.asarray(predicted)
    if not len(y) or y.shape != p.shape or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError('Invalid metric inputs')
    result = dict(mae=float(np.mean(abs(y-p))), rmse=float(np.sqrt(np.mean((y-p)**2))),
                  r2='', spearman='', r2_reason='', spearman_reason='')
    if not eeg_model:
        result.update(r2_reason='Not reported for constant benchmark', spearman_reason='Constant benchmark')
    else:
        if len(y) < 2 or np.ptp(y) == 0:
            result['r2_reason'] = 'Fewer than two observations or constant observed ratings'
        else:
            result['r2'] = float(1 - np.sum((y-p)**2) / np.sum((y-y.mean())**2))
        if len(y) < 2 or np.ptp(y) == 0 or np.ptp(p) == 0:
            result['spearman_reason'] = 'Fewer than two observations or constant input'
        else:
            result['spearman'] = float(spearmanr(y, p).statistic)
    return result


def evaluate_fold(dimension, y, x, groups, ids, fold, grids, models=None):
    models = tuple(MODELS if models is None else models)
    if not models or len(set(models)) != len(models) or not set(models) <= set(MODELS):
        raise ValueError('Invalid evaluation model list')
    if any(model in GRIDS and model not in grids for model in models):
        raise ValueError('Missing parameter grid for requested model')
    predictions = []; scores = []; logs = []; selected = []; participant_metrics = []
    a = fold['train']; b = fold['test']
    for model in models:
        reason = ''; best = None; params = {}
        if model in grids:
            best, candidate_scores, candidate_logs = tune(model, grids[model], x, y, groups, fold)
            scores.extend(candidate_scores); logs.extend(candidate_logs)
            if best is None:
                reason = 'All planned candidates invalid'
            else:
                params = grids[model][best['candidate_index']]
        prediction = None
        if not reason:
            log = dict(model=model, candidate_index='' if best is None else best['candidate_index'], inner_fold='',
                       stage='outer', n_train=len(a), n_validation=len(b), scaler_mean_sha256='', scaler_variance_sha256='', warnings='', reason='')
            try:
                prediction, audit = predict_fit(model, params, x[a], y[a], x[b]); log.update(audit)
            except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError, AssertionError) as error:
                reason = f'{type(error).__name__}: {error}'; log['reason'] = reason
            logs.append(log)
        selected.append(dict(model=model, parameters=json.dumps(params),
                             candidate_index='' if best is None else best['candidate_index'],
                             inner_participant_mae='' if best is None else best['inner_participant_mae'],
                             status='failed' if reason else 'predicted', reason=reason))
        for k, index in enumerate(b):
            predictions.append(dict(model=model, trial_id=ids[index], actual=float(y[index]),
                                    prediction='' if prediction is None else float(prediction[k]), reason=reason))
        values = metrics(y[b], prediction, eeg_model=model in grids) if prediction is not None else dict(
            mae='', rmse='', r2='', spearman='', r2_reason=reason, spearman_reason=reason)
        participant_metrics.append(dict(model=model, n_test=len(b), status='failed' if reason else 'predicted', **values))
    return dict(dimension=dimension, participant=fold['participant'], predictions=predictions,
                candidate_scores=scores, fit_audit=logs, selected=selected, participant_metrics=participant_metrics)


def summarize(rows, dimensions, n_people, models=None):
    result = []
    for d in dimensions:
        for model in (MODELS if models is None else models):
            subset = [r for r in rows if r['dimension'] == d and r['model'] == model]
            complete = len(subset) == n_people and all(r['mae'] != '' for r in subset)
            row = dict(dimension=d, model=model, status='complete' if complete else 'incomplete',
                       planned_participants=n_people, evaluated_participants=sum(r['mae'] != '' for r in subset))
            for metric in ('mae', 'rmse'):
                vals = [r[metric] for r in subset if r[metric] != '']
                row[metric+'_mean'] = float(np.mean(vals)) if complete else ''
                row[metric+'_sd'] = float(np.std(vals, ddof=1)) if complete and len(vals) > 1 else ''
            for metric in ('r2', 'spearman'):
                vals = [r[metric] for r in subset if r[metric] != '']
                row[metric+'_valid_participants'] = len(vals)
                row[metric+'_median'] = float(np.median(vals)) if vals else ''
                row[metric+'_q25'] = float(np.quantile(vals, .25)) if vals else ''
                row[metric+'_q75'] = float(np.quantile(vals, .75)) if vals else ''
            result.append(row)
    return result


def run(active, report_path, output, workers=4):
    if output.exists() and any(output.iterdir()):
        raise ValueError('ML output is not empty; choose a fresh --output')
    metadata, x, features, source = load_inputs(active)
    summary = json.loads(source.read_text(encoding='utf-8'))
    target_path = source.parent / 'targets_private.csv'
    if sha(target_path) != summary['output_sha256']['targets_private.csv']:
        raise ValueError('Rating snapshot changed')
    ratings = align_ratings(metadata, read_csv(target_path))
    groups = np.array([r['participant_id'] for r in metadata]); ids = np.array([r['trial_id'] for r in metadata])
    folds = splits(groups)
    output.mkdir(parents=True, exist_ok=True); (output / 'folds').mkdir()
    settings = dict(PLAN, date=str(date.today()), sklearn_version=sklearn.__version__, numpy_version=np.__version__,
                    code_sha256=sha(Path(__file__)), dataset_summary_sha256=sha(source), targets_sha256=sha(target_path),
                    report_sha256=sha(report_path), feature_columns=features, dimensions=list(DIMENSIONS),
                    workers=workers, blas_threads=1, execution='Separate worker processes; warning capture isolated')
    # Parameters not searched follow the recorded installed sklearn defaults.
    settings['estimator_defaults'] = {m: {k: v for k, v in estimator(m, GRIDS[m][0] if m in GRIDS else {}).get_params(deep=True).items()
                                        if isinstance(v, (str, int, float, bool, type(None)))} for m in MODELS}
    (output / 'ml_plan.json').write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')
    split_rows = []
    for fold in folds:
        for i in fold['test']:
            split_rows.append(dict(held_out_participant=fold['participant'], stage='outer_test', inner_fold='', trial_id=ids[i], participant_id=groups[i]))
        for si, (a, b) in enumerate(fold['inner']):
            for stage, indices in [('inner_train', a), ('inner_validation', b)]:
                for i in indices:
                    split_rows.append(dict(held_out_participant=fold['participant'], stage=stage, inner_fold=si, trial_id=ids[i], participant_id=groups[i]))
    write_csv(output / 'splits_private.csv', split_rows, list(split_rows[0]))
    # Freeze plan and splits before evaluating any held-out predictions.
    plan_hash = sha(output / 'ml_plan.json'); split_hash = sha(output / 'splits_private.csv')
    results = []
    with threadpool_limits(limits=1), ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker) as pool:
        futures = {pool.submit(evaluate_fold, d, ratings[:, di], x, groups, ids, fold, GRIDS): (di, fold['participant'])
                   for di, d in enumerate(DIMENSIONS) for fold in folds}
        for future in as_completed(futures):
            result = future.result()
            result['plan_sha256'] = plan_hash
            path = output / 'folds' / f"{result['dimension']}_{result['participant']}.json"
            path.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
            results.append(result)
            print(f"Completed {len(results)}/132 outer target/participant evaluations", flush=True)
    results.sort(key=lambda r: (list(DIMENSIONS).index(r['dimension']), r['participant']))
    tables = {}
    for key in ('predictions', 'candidate_scores', 'fit_audit', 'selected', 'participant_metrics'):
        tables[key+'_private.csv'] = [dict(dimension=r['dimension'], participant_id=r['participant'], **row)
                                     for r in results for row in r[key]]
    metric_rows = tables['participant_metrics_private.csv']
    tables['performance_summary.csv'] = summarize(metric_rows, list(DIMENSIONS), 22)
    lookup = {(r['dimension'], r['participant_id'], r['model']): r for r in metric_rows}
    comparisons = []
    for d in DIMENSIONS:
        for p in sorted(set(groups)):
            for model in GRIDS:
                for baseline in ['dummy_mean', 'dummy_median']:
                    r = lookup[d, p, model]; b = lookup[d, p, baseline]
                    comparisons.append(dict(dimension=d, participant_id=p, model=model, baseline=baseline,
                        mae_difference='' if r['mae'] == '' or b['mae'] == '' else r['mae']-b['mae'],
                        rmse_difference='' if r['rmse'] == '' or b['rmse'] == '' else r['rmse']-b['rmse']))
    tables['baseline_comparisons_private.csv'] = comparisons
    for name, rows in tables.items(): write_csv(output / name, rows, list(rows[0]))
    if sha(source) != settings['dataset_summary_sha256'] or sha(target_path) != settings['targets_sha256']:
        raise ValueError('Dataset changed during evaluation')
    for name, digest in summary['output_sha256'].items():
        if sha(source.parent / name) != digest: raise ValueError('Snapshot input changed during evaluation')
    if sha(output / 'ml_plan.json') != plan_hash or sha(output / 'splits_private.csv') != split_hash:
        raise ValueError('Frozen ML plan/splits changed')
    final = dict(date=str(date.today()), status='nested_evaluation_completed', trials=352, participants=22,
                 dimensions=6, outer_target_folds=132, models_per_target=5,
                 failed_outer_models=sum(r['status']=='failed' for r in tables['selected_private.csv']),
                 invalid_candidates=sum(r['reason']!='' for r in tables['candidate_scores_private.csv']),
                 excluded_trials=0, artifact_free_certification=False, generalization_to_new_objects_tested=False,
                 dataset_summary_sha256=sha(source), plan_sha256=plan_hash,
                 output_sha256={n: sha(output / n) for n in (*tables, 'splits_private.csv', 'ml_plan.json')},
                 fold_sha256={p.name: sha(p) for p in sorted((output / 'folds').glob('*.json'))})
    (output / 'ml_summary.json').write_text(json.dumps(final, indent=2) + '\n', encoding='utf-8')
    lines = ['# EEG rating prediction: nested participant-held-out evaluation', '',
             'All 352 trials from 22 participants retained. Each test person is absent from all training, scaling and parameter selection for that fold. Targets remain the original ratings. All 140 EEG delta features enter; no metadata, object identity, other ratings or held-out rating means enter predictors.', '',
             '## Prediction error in rating points', '',
             'Lower MAE is better. MAE 1 means predictions differ from ratings by about one point on average. Mean/median dummies ignore EEG and predict a training-set constant.', '',
             '| Rating | Model | Mean participant MAE | SD | Mean participant RMSE | Status |',
             '| --- | --- | ---: | ---: | ---: | --- |']
    for r in tables['performance_summary.csv']:
        fmt = lambda k: 'N/A' if r[k] == '' else f'{r[k]:.4f}'
        lines.append(f"| {r['dimension']} | {r['model']} | {fmt('mae_mean')} | {fmt('mae_sd')} | {fmt('rmse_mean')} | {r['status']} |")
    lines += ['', f"Outer model failures: {final['failed_outer_models']}; invalid candidates: {final['invalid_candidates']}. Failures remain recorded, not silently replaced or dropped from full-coverage summaries.", '',
              '## Interpretation', '',
              'Compare each EEG model with both benchmarks, using the paired participant differences. Lower mean error alone is descriptive, not a statistically significant improvement. Choosing the lowest outer error after evaluation does not independently validate that winning model. R2 and Spearman have valid-count/undefined handling in the summary tables; dummy R2/Spearman are not reported. Negative R2 is retained. Continuous predictions are not rounded or clipped.', '',
              'All candidates use the same inner shuffled participant splits. Selection uses equally weighted participant MAEs over all inner out-of-fold predictions, not trial-weighted or unweighted-fold mean scores. First listed candidate wins exact ties. Ridge/SVR scalers are fit on each training subset, with training counts/means/variances checked and hashes logged; RF uses original unscaled features. No test-driven grid changes were made.', '',
              'Filter-only features can contain artifacts and task/eye-state/movement signals. Prediction is not proof of emotion-specific neural activity or causation. This evaluates new participants from a similar population doing the same eight-object task, not unseen objects or external settings. Twenty-two participants limit certainty; the 352 trials are not 352 independent people. No final deployment model is trained by this evaluation command.', '',
              '- [Participant-level performance summary](performance_summary.csv)',
              '- [All held-out predictions](predictions_private.csv)',
              '- [Paired benchmark differences; negative favours EEG](baseline_comparisons_private.csv)',
              '- [All candidate scores](candidate_scores_private.csv)',
              '- [Selected parameters and failures](selected_private.csv)',
              '- [Fit-local scaler audit and warnings](fit_audit_private.csv)',
              '- [Frozen settings](ml_plan.json)',
              '- [Checksums and run counts](ml_summary.json)', '',
              'Implementation references: [GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html), [Pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html). Research outputs remain local/private; no GitHub push.', '']
    (output / 'ML_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({k:v for k,v in final.items() if k not in ('output_sha256', 'fold_sha256')}, indent=2))
    return 0
