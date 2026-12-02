"""Exploratory feature/PLS/Elastic Net comparison; never promote the live model."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
import warnings

import numpy as np
import sklearn
from sklearn.cross_decomposition import PLSRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from tactisense.preprocessing.eeg_all_data import sha
from tactisense.ingestion.eeg_audit import read_csv, write_csv
from tactisense.features.eeg_features import FEATURES
from tactisense.analysis.eeg_mixed_models import load_inputs
from tactisense.ml.eeg_ml import array_hash, balanced_mae, metrics, splits, initialize_worker
from tactisense.analysis.eeg_rating_associations import align_ratings
from tactisense.ingestion.questionnaires import ROOT, DIMENSIONS

DEFAULT_OUTPUT = ROOT/'data/derived/ml_feature_exploration_v1'
GRIDS = dict(pls=[dict(n_components=n) for n in [1,2,5]],
             elastic_net=[dict(alpha=a,l1_ratio=l) for a,l in product([.01,.1,1.],[.1,.5,.9])])
VARIANTS = ['original_delta','relative_delta','log_absolute_change']
CONFIGS = [f'{m}__{v}' for v in VARIANTS for m in GRIDS]
OUTPUT_MODELS = [*CONFIGS,'inner_selected','dummy_mean','dummy_median']
PLAN = dict(status='exploratory_supplement_not_preregistered',
    rationale='User authorised a separate feature/PLS/Elastic Net experiment after weak original ML results; same previously inspected dataset',
    grids=GRIDS,variant_order=VARIANTS,configuration_order=CONFIGS,
    primary_exploratory_pipeline='inner_selected: choose family, feature set and hyperparameters only from inner participant-balanced OOF MAE',
    fixed_configuration_results='Six pipelines tune hyperparameters internally; outer comparisons are descriptive, not a new independent winner test',
    outer='22 participant-held-out folds identical to original evaluation',
    inner='Five shuffled participant-group folds, seed42, identical for every candidate in a given outer fold',
    tie_break='First listed configuration/candidate on exact ties; no revised grid after outcomes',
    features=dict(original_delta='140 original touch-minus-reference absolute/relative powers',
                  relative_delta='70 original relative-power touch-minus-reference values',
                  log_absolute_change='70 log10(touch absolute power)-log10(reference absolute power); strictly positive power required, no floor/epsilon'),
    transforms='Feature formulas are fixed and target-independent; StandardScaler and PLS components fit on each training subset only',
    pls=dict(scale=False,max_iter=1000,tol=1e-6),
    elastic_net=dict(max_iter=20000,tol=1e-4,selection='cyclic',random_state=42),
    targets='Original six continuous 0-5 ratings, no label binning, external centering, clipping or rounding',
    failures='Log every failed fit/warning; any failed inner fit invalidates candidate. No outer fallback, hidden exclusion or partial-coverage mean',
    benchmarks='Training-only trial mean/median refitted per outer fold; compare saved original Ridge/SVR/RF results on identical people/trials',
    metric_weighting='Mean/SD of participant MAE/RMSE; median/IQR/count of defined R2/Spearman; full failed positions preserved',
    exclusions=0,quality_gating=False,artifact_repair=False,
    interpretation='Exploratory reuse of 22 people/352 trials, not fresh independent confirmation. Improvements may not replicate. No prototype/model replacement, new population/object validation, confidence calibration or causal emotion claim')


def build_variants(ids, rows, original):
    ids=list(ids); lookup={r['trial_id']:r for r in rows}
    expected={'trial_id',*[f'{period}_{f}' for period in ['reference','touch','delta'] for f in FEATURES]}
    if len(set(ids))!=len(ids) or len(lookup)!=len(rows) or set(lookup)!=set(ids) or any(set(r)!=expected for r in rows):
        raise ValueError('Feature rows/schema/identities do not match frozen trials')
    values={period:np.array([[float(lookup[i][f'{period}_{f}']) for f in FEATURES] for i in ids])
            for period in ['reference','touch','delta']}
    if any(not np.isfinite(x).all() for x in values.values()):
        raise ValueError('Nonfinite source features; no silent exclusions')
    np.testing.assert_allclose(values['delta'],original,rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(values['touch']-values['reference'],original,rtol=1e-12,atol=1e-12)
    absolute=np.array([f.endswith('_absolute') for f in FEATURES]); relative=~absolute
    reference=values['reference'][:,absolute]; touch=values['touch'][:,absolute]
    if np.any(reference<=0) or np.any(touch<=0):
        raise ValueError('Log power requires strictly positive values; no invented offsets or trial drops')
    return dict(original_delta=np.asarray(original).copy(),relative_delta=original[:,relative].copy(),
                log_absolute_change=np.log10(touch)-np.log10(reference))


def estimator(model, params):
    if model=='pls': return make_pipeline(StandardScaler(),PLSRegression(**PLAN['pls'],**params))
    if model=='elastic_net': return make_pipeline(StandardScaler(),ElasticNet(**PLAN['elastic_net'],**params))
    raise ValueError('Unknown exploration model')


def predict_fit(model, params, xtrain, ytrain, xtest):
    fitted=estimator(model,params)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fitted.fit(xtrain,ytrain)
        prediction=np.asarray(fitted.predict(xtest)).reshape(-1)
    warning_text=' | '.join(dict.fromkeys(str(w.message) for w in caught))
    if any(issubclass(w.category,ConvergenceWarning) for w in caught):
        raise ValueError('Convergence warning: '+warning_text)
    if prediction.shape!=(len(xtest),) or not np.isfinite(prediction).all():
        raise ValueError('Invalid exploration predictions')
    scaler=fitted.steps[0][1]
    np.testing.assert_allclose(scaler.mean_,xtrain.mean(axis=0),rtol=1e-12,atol=1e-14)
    if scaler.n_samples_seen_!=len(xtrain): raise ValueError('Scaler count differs')
    return prediction,dict(scaler_mean_sha256=array_hash(scaler.mean_),scaler_variance_sha256=array_hash(scaler.var_),warnings=warning_text)


def evaluate_fold(dimension,y,variants,groups,ids,fold,grids=None):
    grids=GRIDS if grids is None else grids
    scores=[]; logs=[]; selected=[]; predictions=[]; participant_metrics=[]; outer_values={}
    a,b=fold['train'],fold['test']
    configs=[(v,m) for v in VARIANTS for m in grids]
    for variant,family in configs:
        name=family+'__'+variant; x=variants[variant]; candidates=grids[family]; candidates_for_config=[]
        for ci,params in enumerate(candidates):
            oof=np.full(len(y),np.nan); reason=''
            for si,(train,val) in enumerate(fold['inner']):
                log=dict(model=name,candidate_index=ci,stage='inner',inner_fold=si,n_train=len(train),n_validation=len(val),
                         scaler_mean_sha256='',scaler_variance_sha256='',warnings='',reason='')
                try:
                    p,audit=predict_fit(family,params,x[train],y[train],x[val]); oof[val]=p; log.update(audit)
                except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError,AssertionError) as error:
                    log['reason']=f'{type(error).__name__}: {error}'; reason='At least one inner fit failed'
                logs.append(log)
            score=dict(model=name,candidate_index=ci,parameters=json.dumps(params,sort_keys=True),
                       inner_participant_mae='' if reason else balanced_mae(y[a],oof[a],groups[a]),
                       reason=reason,selected=False)
            candidates_for_config.append(score); scores.append(score)
        valid=[r for r in candidates_for_config if r['inner_participant_mae']!='']
        best=min(valid,key=lambda r:r['inner_participant_mae']) if valid else None
        reason='All candidates invalid' if best is None else ''; prediction=None
        if best is not None:
            best['selected']=True
            log=dict(model=name,candidate_index=best['candidate_index'],stage='outer',inner_fold='',n_train=len(a),n_validation=len(b),
                     scaler_mean_sha256='',scaler_variance_sha256='',warnings='',reason='')
            try:
                prediction,audit=predict_fit(family,candidates[best['candidate_index']],x[a],y[a],x[b]); log.update(audit)
            except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError,AssertionError) as error:
                reason=f'{type(error).__name__}: {error}'; log['reason']=reason
            logs.append(log)
        selected.append(dict(model=name,configuration=name,parameters='' if best is None else best['parameters'],
                             candidate_index='' if best is None else best['candidate_index'],
                             inner_participant_mae='' if best is None else best['inner_participant_mae'],reason=reason))
        outer_values[name]=(prediction,reason)
    # Family + feature selection happens only on training-person inner scores.
    valid=[r for r in selected if r['inner_participant_mae']!='']
    winner=min(valid,key=lambda r:r['inner_participant_mae']) if valid else None
    if winner is None:
        selected.append(dict(model='inner_selected',configuration='',parameters='',candidate_index='',inner_participant_mae='',reason='All configurations invalid'))
        outer_values['inner_selected']=(None,'All configurations invalid')
    else:
        selected.append(dict(winner,model='inner_selected'))
        outer_values['inner_selected']=outer_values[winner['configuration']]
    for model in ['dummy_mean','dummy_median']:
        value=float(np.mean(y[a]) if model=='dummy_mean' else np.median(y[a]))
        outer_values[model]=(np.full(len(b),value),'')
        selected.append(dict(model=model,configuration=model,parameters='{}',candidate_index='',inner_participant_mae='',reason=''))
    for model,(prediction,reason) in outer_values.items():
        for j,index in enumerate(b):
            predictions.append(dict(model=model,trial_id=str(ids[index]),actual=float(y[index]),
                                    prediction='' if prediction is None else float(prediction[j]),reason=reason))
        values=metrics(y[b],prediction,eeg_model=not model.startswith('dummy_')) if prediction is not None else dict(
            mae='',rmse='',r2='',spearman='',r2_reason=reason,spearman_reason=reason)
        participant_metrics.append(dict(model=model,n_test=len(b),status='failed' if reason else 'predicted',**values))
    return dict(dimension=dimension,participant=fold['participant'],predictions=predictions,candidate_scores=scores,
                fit_audit=logs,selected=selected,participant_metrics=participant_metrics)


def summarize(rows,dimensions,models,n_people):
    result=[]
    for d in dimensions:
        for model in models:
            subset=[r for r in rows if r['dimension']==d and r['model']==model]
            if len({r['participant_id'] for r in subset})!=len(subset): raise ValueError('Duplicate participant metrics')
            complete=len(subset)==n_people and all(r['mae']!='' for r in subset)
            out=dict(dimension=d,model=model,status='complete' if complete else 'incomplete',
                     planned_participants=n_people,evaluated_participants=sum(r['mae']!='' for r in subset))
            for metric in ['mae','rmse']:
                v=[float(r[metric]) for r in subset if r[metric]!='']
                out[metric+'_mean']=float(np.mean(v)) if complete else ''
                out[metric+'_sd']=float(np.std(v,ddof=1)) if complete and len(v)>1 else ''
            for metric in ['r2','spearman']:
                v=[float(r[metric]) for r in subset if r[metric]!='']
                out[metric+'_valid_participants']=len(v)
                for suffix,q in [('median',.5),('q25',.25),('q75',.75)]:
                    out[metric+'_'+suffix]=float(np.quantile(v,q)) if v else ''
            result.append(out)
    return result


def run(active,output=DEFAULT_OUTPUT,workers=4):
    active=Path(active); output=Path(output)
    if output.exists() and any(output.iterdir()): raise ValueError('Exploration output is not empty; choose a fresh --output')
    if not 1<=workers<=4: raise ValueError('Workers must be 1..4')
    metadata,x,features,source=load_inputs(active)
    pointer=json.loads(active.read_text(encoding='utf-8')); dataset=json.loads(source.read_text(encoding='utf-8'))
    targets=source.parent/'targets_private.csv'; raw_features=active.parent/pointer['features']
    if sha(targets)!=dataset['output_sha256']['targets_private.csv'] or sha(raw_features)!=pointer['features_sha256']:
        raise ValueError('Frozen targets/features changed')
    y=align_ratings(metadata,read_csv(targets)); groups=np.array([r['participant_id'] for r in metadata]); ids=np.array([r['trial_id'] for r in metadata])
    variants=build_variants(ids,read_csv(raw_features),x)
    old_summary=active.parent/pointer['ml_summary']
    if sha(old_summary)!=pointer['ml_summary_sha256']: raise ValueError('Original comparison summary changed')
    old=json.loads(old_summary.read_text(encoding='utf-8'))
    watched={str(p.resolve()):sha(p) for p in [active,source,targets,raw_features,old_summary]}
    for name,digest in old['output_sha256'].items():
        path=old_summary.parent/name
        if sha(path)!=digest: raise ValueError('Original comparison output changed')
        watched[str(path.resolve())]=digest
    # Protect frozen dataset and both prototype bundles without changing active pointers.
    for name in dataset['output_sha256']:
        path=source.parent/name
        if sha(path)!=dataset['output_sha256'][name]: raise ValueError('Frozen dataset changed')
        watched[str(path.resolve())]=sha(path)
    for folder in ['prototype_model_v1','prototype_selected_model_v2']:
        for path in (active.parent/folder).glob('*'):
            if path.is_file(): watched[str(path.resolve())]=sha(path)
    folds=splits(groups)
    output.mkdir(parents=True,exist_ok=True); (output/'folds').mkdir()
    plan=dict(PLAN,created_utc=datetime.now(timezone.utc).isoformat(),code_sha256=sha(Path(__file__)),
              sklearn_version=sklearn.__version__,numpy_version=np.__version__,workers=workers,blas_threads=1,
              feature_columns=dict(original_delta=features,relative_delta=[f for f in features if f.endswith('_relative')],
                                   log_absolute_change=['log10_ratio_'+f for f in FEATURES if f.endswith('_absolute')]),
              feature_shapes={v:list(a.shape) for v,a in variants.items()},source_sha256=watched)
    (output/'exploration_plan.json').write_text(json.dumps(plan,indent=2)+'\n',encoding='utf-8')
    split_rows=[]
    for fold in folds:
        for i in fold['test']:
            split_rows.append(dict(held_out_participant=fold['participant'],stage='outer_test',inner_fold='',trial_id=ids[i],participant_id=groups[i]))
        for si,(a,b) in enumerate(fold['inner']):
            for stage,indices in [('inner_train',a),('inner_validation',b)]:
                for i in indices: split_rows.append(dict(held_out_participant=fold['participant'],stage=stage,inner_fold=si,trial_id=ids[i],participant_id=groups[i]))
    write_csv(output/'splits_private.csv',split_rows,list(split_rows[0]))
    plan_hash=sha(output/'exploration_plan.json'); split_hash=sha(output/'splits_private.csv')
    np.savez_compressed(output/'feature_matrices_private.npz',**variants,trial_ids=ids)
    results=[]
    with threadpool_limits(limits=1),ProcessPoolExecutor(max_workers=workers,initializer=initialize_worker) as pool:
        futures=[pool.submit(evaluate_fold,d,y[:,di],variants,groups,ids,fold) for di,d in enumerate(DIMENSIONS) for fold in folds]
        for future in as_completed(futures):
            result=future.result(); result['plan_sha256']=plan_hash; results.append(result)
            (output/'folds'/f"{result['dimension']}_{result['participant']}.json").write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
            print(f'Exploration complete: {len(results)}/132 target/participant folds',flush=True)
    results.sort(key=lambda r:(list(DIMENSIONS).index(r['dimension']),r['participant']))
    tables={key+'_private.csv':[dict(dimension=r['dimension'],participant_id=r['participant'],**row) for r in results for row in r[key]]
            for key in ['predictions','candidate_scores','fit_audit','selected','participant_metrics']}
    current=tables['participant_metrics_private.csv']
    tables['performance_summary.csv']=summarize(current,list(DIMENSIONS),OUTPUT_MODELS,22)
    previous=read_csv(old_summary.parent/'participant_metrics_private.csv')
    all_rows=current+[r for r in previous if r['model'] in ['ridge','svr','random_forest']]
    tables['comparison_summary.csv']=summarize(all_rows,list(DIMENSIONS),[*OUTPUT_MODELS,'ridge','svr','random_forest'],22)
    baseline_lookup={(r['dimension'],r['participant_id'],r['model']):r for r in previous}
    prediction_lookup={(r['dimension'],r['participant_id'],r['trial_id'],r['model']):r for r in read_csv(old_summary.parent/'predictions_private.csv')}
    for r in current:
        if r['model'].startswith('dummy_'):
            before=baseline_lookup[r['dimension'],r['participant_id'],r['model']]
            for key in ['mae','rmse']: np.testing.assert_allclose(r[key],float(before[key]),rtol=1e-12,atol=1e-12)
    for r in tables['predictions_private.csv']:
        if r['model'].startswith('dummy_'):
            before=prediction_lookup[r['dimension'],r['participant_id'],r['trial_id'],r['model']]
            np.testing.assert_allclose(r['prediction'],float(before['prediction']),rtol=1e-12,atol=1e-12)
    comparisons=[]; lookup={(r['dimension'],r['participant_id'],r['model']):r for r in all_rows}
    for d in DIMENSIONS:
        for model in [*CONFIGS,'inner_selected']:
            for person in np.unique(groups):
                r=lookup[d,str(person),model]
                for baseline in ['dummy_mean','dummy_median','ridge','svr','random_forest']:
                    b=lookup[d,str(person),baseline]
                    comparisons.append(dict(dimension=d,participant_id=str(person),model=model,baseline=baseline,
                        mae_difference='' if r['mae']=='' or b['mae']=='' else float(r['mae'])-float(b['mae']),
                        rmse_difference='' if r['rmse']=='' or b['rmse']=='' else float(r['rmse'])-float(b['rmse'])))
    tables['paired_comparisons_private.csv']=comparisons
    for name,rows in tables.items(): write_csv(output/name,rows,list(rows[0]))
    if sha(output/'exploration_plan.json')!=plan_hash or sha(output/'splits_private.csv')!=split_hash:
        raise ValueError('Frozen exploration plan/splits changed')
    for path,digest in watched.items():
        if sha(Path(path))!=digest: raise ValueError('A preserved source/output changed during exploration')
    summary=dict(status='exploratory_comparison_completed',trials=352,participants=22,excluded_trials=0,
                 outer_target_folds=len(results),inner_fits=sum(r['stage']=='inner' for r in tables['fit_audit_private.csv']),
                 logged_outer_model_fits=sum(r['stage']=='outer' for r in tables['fit_audit_private.csv']),
                 failed_fits=sum(bool(r['reason']) for r in tables['fit_audit_private.csv']),
                 invalid_candidates=sum(bool(r['reason']) for r in tables['candidate_scores_private.csv']),
                 failed_outer_predictions=sum(bool(r['reason']) for r in tables['selected_private.csv']),
                 plan_sha256=plan_hash,split_sha256=split_hash,prototype_replaced=False,independent_external_validation=False,
                 output_sha256={name:sha(output/name) for name in [*tables,'feature_matrices_private.npz','exploration_plan.json','splits_private.csv']},
                 fold_sha256={p.name:sha(p) for p in sorted((output/'folds').glob('*.json'))})
    (output/'exploration_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    write_report(output,tables,summary)
    return 0


def write_report(output,tables,summary):
    rows=tables['comparison_summary.csv']
    lookup={(r['dimension'],r['model']):r for r in rows}
    lines=['# Exploratory EEG feature and regression comparison','',
           'All 352 trials / 22 participants retained. Current prototype, original evaluation and model bundles unchanged. This experiment reuses a previously inspected dataset; it is not new independent validation.','',
           'The main exploratory pipeline chooses feature set, PLS/Elastic Net family and parameters using training-participant inner predictions only. Its outer test person is not involved in those choices. Six separately tuned configuration results are also reported, without treating a post-hoc outer winner as independently validated.','',
           '## Main exploratory pipeline versus previous models','',
           'MAE in original 0–5 rating points; lower is better. Participant errors are weighted equally. No classification accuracy or calibrated confidence percentage is calculated.','',
           '| Rating | Inner-selected pipeline | Original Ridge | Original SVR | Original RF | Training mean | Training median |',
           '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    def fmt(row,key='mae_mean'): return 'N/A' if row[key]=='' else f'{row[key]:.4f}'
    for d in DIMENSIONS:
        lines.append('| '+d+' | '+' | '.join(fmt(lookup[d,m]) for m in ['inner_selected','ridge','svr','random_forest','dummy_mean','dummy_median'])+' |')
    lines+=['','## Complete configuration results','','| Rating | Configuration | MAE | RMSE | Participants | Status |','| --- | --- | ---: | ---: | ---: | --- |']
    for r in tables['performance_summary.csv']:
        lines.append(f"| {r['dimension']} | {r['model']} | {fmt(r)} | {fmt(r,'rmse_mean')} | {r['evaluated_participants']}/22 | {r['status']} |")
    lines+=['','## Methods and limits','',
            '- Original features: all 140 absolute/relative touch-minus-reference powers. Relative features: 70 relative-power differences. Log features: 70 log10 touch/reference absolute-power ratios, strictly positive input, no epsilon or outcome-driven floor.',
            '- PLS components: 1, 2, 5. Elastic Net alpha: .01, .1, 1; l1_ratio: .1, .5, .9. Both use training-only StandardScaler. PLS components are learned inside each fit. Original six questionnaire targets remain unchanged.',
            '- Outer participant and shuffled grouped inner splits match the original evaluation. Exact ties use first listed candidates/configurations. Mean/median benchmark predictions were recomputed and matched to original held-out predictions.',
            '- Missing/failed fits are logged and preserved. No partial-coverage mean, silent participant drops, trial exclusions or automatic replacement. R²/Spearman retain undefined positions.',
            '- Original grids and dataset were not changed. This is an exploratory supplement proposed after viewing the original results, not a preregistered or external confirmation. Repeated searches can overstate gains; no significance claim is made.',
            '- Filtering and feature transforms do not prove artifact repair, emotion specificity or real-world validity. These are only 22 independent participants performing the same eight-object task.',
            f"- Inner fits: {summary['inner_fits']}; logged outer fitted models: {summary['logged_outer_model_fits']}; failed fits: {summary['failed_fits']}; invalid candidates: {summary['invalid_candidates']}; failed outer model entries: {summary['failed_outer_predictions']}.",
            '- No prototype promotion, new deployed model, data deletion, source-report rewrite or GitHub push.',
            '', 'Files: [summary](exploration_summary.json), [frozen plan](exploration_plan.json), [comparison](comparison_summary.csv), [participant metrics](participant_metrics_private.csv), [paired differences](paired_comparisons_private.csv), [selected pipelines](selected_private.csv).']
    (output/'EXPLORATION_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
