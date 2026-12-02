"""All-data EEG factorial random-intercept models with explicit diagnostics."""

from collections import Counter
import json
from pathlib import Path
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import patsy
import scipy
from scipy.stats import chi2, false_discovery_control, kurtosis, norm, probplot, skew
import statsmodels
from statsmodels.regression.mixed_linear_model import MixedLM

from tactisense.preprocessing.eeg_all_data import sha
from tactisense.ingestion.eeg_audit import read_csv, write_csv
from tactisense.features.eeg_features import FEATURES
from tactisense.ingestion.questionnaires import CONDITIONS


FORMULA='C(object_code, Sum) * C(condition, Sum) * C(gender, Sum)'
PLAN=dict(analysis='140 EEG factorial mixed models',response='Original-scale touch-minus-reference feature; negative values retained',
    fixed_effects=FORMULA,random_effects='Participant-specific intercept only',estimation='REML',
    coding=dict(object_code=[f'O{n:02d}' for n in range(1,9)],condition=list(CONDITIONS),gender=['female','male']),
    optimizers=['lbfgs','bfgs'],maxiter=1000,
    optimizer_fallback='Retry same model/data with BFGS after exception, nonconvergence or invalid uncertainty; never select by p-value',
    tests='Joint Wald chi-square for each non-intercept term; asymptotic, not small-sample-corrected',
    confidence_intervals='Pointwise 95% normal-Wald fixed-effect coefficient CIs, no multiplicity adjustment',
    families=dict(object=140,condition_and_object_condition=280,gender_and_interactions=560),
    correction='BH .05 per full family; BY sensitivity in same family; no global study-wide guarantee',
    nonestimable='Report N/A with reason; use 1 only at planned BH/BY adjustment position',
    covariance_guard='Finite positive uncertainty diagonals, positive-definite fixed-effect correlation matrix (min eigenvalue > 1e-10), nonnegative random variance and positive residual variance; fixed coefficients must agree with closed-form GLS at fitted variances',
    gls_guard='Max coefficient discrepancy <= 1e-6 * response SD + 1e-12. Added after independent validation invalidated 16 apparently converged boundary fits in v1; v2 refits identical models/data.',
    diagnostic_flags=dict(abs_skew_over=1,excess_kurtosis_over=3,max_abs_standardized_residual_over=4,
        condition_residual_variance_ratio_over=2,participant_residual_variance_ratio_over=4),
    diagnostic_interpretation='Descriptive prompts for assumption review, not hypothesis tests or automatic trial exclusion',
    artifact_correction=False,quality_based_exclusion=False,fit_scaling=False,
    limitations='Filter-only data; 22 participants; observational gender; eye state/block-order confounding; no random slopes or robust small-sample inference',
    origin='Existing report Section 3.11.3 plus explicit numerical/diagnostic safeguards recorded before fitting; not preregistered')


def design(metadata):
    frame=pd.DataFrame(metadata)
    required={'participant_id','object_code','condition','gender'}
    if not required<=set(frame.columns) or frame[list(required)].isna().any().any():
        raise ValueError('Missing design metadata')
    for name,levels in PLAN['coding'].items():
        if not set(frame[name])<=set(levels):
            raise ValueError('Unknown factor level')
        frame[name]=pd.Categorical(frame[name],categories=levels,ordered=True)
    counts=frame.groupby(['object_code','condition','gender'],observed=False).size()
    if len(counts)!=32 or np.any(counts.to_numpy()==0):
        raise ValueError('Missing factorial cells; do not silently simplify model')
    for _,group in frame.groupby('participant_id',observed=True):
        if group['gender'].nunique()!=1:
            raise ValueError('Inconsistent participant gender')
    matrix=patsy.dmatrix(FORMULA,frame,return_type='dataframe',NA_action='raise')
    x=matrix.to_numpy()
    if x.shape[1]!=32 or np.linalg.matrix_rank(x)!=32:
        raise ValueError('Fixed-effect design is not full rank 32')
    terms={name:list(range(part.start,part.stop)) for name,part in matrix.design_info.term_name_slices.items() if name!='Intercept'}
    families={}
    for term in terms:
        if 'gender' in term:
            families[term]='gender_and_interactions'
        elif 'condition' in term:
            families[term]='condition_and_object_condition'
        else:
            families[term]='object'
    return frame,x,list(matrix.columns),terms,families


def valid_covariance(covariance):
    v=np.asarray(covariance,dtype=float)
    if v.ndim!=2 or v.shape[0]!=v.shape[1] or not np.isfinite(v).all() or np.any(np.diag(v)<=0):
        return False
    scale=np.sqrt(np.diag(v))
    correlation=v/np.outer(scale,scale)
    return bool(np.allclose(v,v.T,rtol=1e-8,atol=1e-14) and np.linalg.eigvalsh(correlation).min()>1e-10)


def wald(beta,covariance,indices):
    b=np.asarray(beta)[indices]
    v=np.asarray(covariance)[np.ix_(indices,indices)]
    if not valid_covariance(v):
        raise ValueError('Invalid term covariance')
    statistic=float(b@np.linalg.solve(v,b))
    if not np.isfinite(statistic) or statistic < -1e-10:
        raise ValueError('Invalid joint Wald statistic')
    statistic=max(statistic,0.)
    return statistic,float(chi2.sf(statistic,len(indices)))


def gls_solution(values,x,people,random_variance,residual_variance):
    """Independent block-inverse GLS check for the random-intercept model."""
    people=np.asarray(people)
    iy=np.empty_like(np.asarray(values,dtype=float)); ix=np.empty_like(np.asarray(x,dtype=float))
    for person in sorted(set(people)):
        mask=people==person
        factor=random_variance/(residual_variance+mask.sum()*random_variance)
        iy[mask]=(np.asarray(values)[mask]-factor*np.asarray(values)[mask].sum())/residual_variance
        ix[mask]=(x[mask]-factor*x[mask].sum(axis=0))/residual_variance
    information=x.T@ix
    return np.linalg.solve(information,x.T@iy),np.linalg.inv(information)


def fit_model(values,x,people):
    y=np.asarray(values,dtype=float)
    if y.ndim!=1 or len(y)!=len(x) or len(y)!=len(people) or not np.isfinite(y).all():
        raise ValueError('Invalid model data; no silent omission')
    attempts=[]
    if np.ptp(y)==0:
        return None,[dict(optimizer='not_attempted',valid=False,converged=False,warnings='',reason='constant response')]
    for method in PLAN['optimizers']:
        fit=None; reason=''; converged=False
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                fit=MixedLM(y,x,groups=np.asarray(people),missing='raise').fit(
                    reml=True,method=method,maxiter=PLAN['maxiter'],disp=False)
                converged=bool(fit.converged)
                covariance=np.asarray(fit.cov_params())
                k=x.shape[1]
                if not converged:
                    reason='optimizer did not converge'
                elif not np.isfinite(fit.fe_params).all() or not np.isfinite(fit.llf):
                    reason='non-finite fixed effects/likelihood'
                elif not valid_covariance(covariance[:k,:k]):
                    reason='invalid fixed-effect covariance'
                elif not np.isfinite(covariance).all() or np.any(np.diag(covariance)<=0):
                    reason='invalid full uncertainty covariance'
                elif not np.isfinite(fit.scale) or fit.scale<=0 or not np.isfinite(fit.cov_re).all() or float(fit.cov_re[0,0])<0:
                    reason='invalid residual/random variance'
                elif any('not positive definite' in str(w.message).casefold() for w in caught):
                    reason='non-positive-definite likelihood Hessian warning'
                else:
                    expected,_=gls_solution(y,x,people,float(fit.cov_re[0,0]),float(fit.scale))
                    if np.max(np.abs(expected-fit.fe_params))>1e-6*np.std(y)+1e-12:
                        reason='fixed effects disagree with generalized least-squares equations'
            except (ValueError,RuntimeError,np.linalg.LinAlgError,FloatingPointError) as error:
                reason=f'{type(error).__name__}: {error}'
        attempts.append(dict(optimizer=method,valid=not bool(reason),converged=converged,
                             warnings=' | '.join(dict.fromkeys(str(w.message) for w in caught)),reason=reason))
        if not reason:
            return fit,attempts
    return None,attempts


def residuals(fit,x,values,people):
    # Closed-form random-intercept BLUP avoids inverting a possibly boundary-zero G.
    marginal=np.asarray(values)-x@fit.fe_params
    tau=float(fit.cov_re[0,0]); sigma=float(fit.scale)
    blup={p:tau*np.sum(marginal[np.asarray(people)==p])/(sigma+np.sum(np.asarray(people)==p)*tau)
          for p in sorted(set(people))}
    fitted=x@fit.fe_params+np.array([blup[p] for p in people])
    return fitted,np.asarray(values)-fitted


def diagnostics(fitted,resid,people,conditions):
    std=float(np.std(resid,ddof=1))
    if std<=0 or not np.isfinite(resid).all():
        raise ValueError('Invalid residual diagnostics')
    variances=[float(np.var(resid[np.asarray(conditions)==c],ddof=1)) for c in CONDITIONS]
    person_variances=[float(np.var(resid[np.asarray(people)==p],ddof=1)) for p in sorted(set(people))]
    ratio=lambda values:float(max(values)/min(values)) if min(values)>0 else float('inf')
    result=dict(residual_skew=float(skew(resid,bias=False)),residual_excess_kurtosis=float(kurtosis(resid,bias=False)),
                max_abs_standardized_residual=float(np.max(np.abs((resid-resid.mean())/std))),
                condition_residual_variance_ratio=ratio(variances),participant_residual_variance_ratio=ratio(person_variances))
    flags=[]
    if abs(result['residual_skew'])>1: flags.append('skew')
    if result['residual_excess_kurtosis']>3: flags.append('heavy_tails')
    if result['max_abs_standardized_residual']>4: flags.append('extreme_residual')
    if result['condition_residual_variance_ratio']>2: flags.append('condition_variance')
    if result['participant_residual_variance_ratio']>4: flags.append('participant_variance')
    return dict(result,diagnostic_flags=';'.join(flags),diagnostic_flagged=bool(flags))


def plot_diagnostics(feature,fitted,resid,people,conditions,path):
    fig,axes=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    colors=np.where(np.asarray(conditions)=='blindfolded','#7354ce','#e68642')
    axes[0,0].scatter(fitted,resid,c=colors,s=9,alpha=.6)
    axes[0,0].axhline(0,color='grey',linewidth=.7)
    axes[0,0].set(xlabel='Conditional fitted value',ylabel='Residual',title='Purple: blindfolded; orange: eyes open')
    probplot(resid,dist='norm',plot=axes[0,1])
    axes[0,1].set_title('Residual normal Q-Q (diagnostic only)')
    axes[1,0].boxplot([resid[np.asarray(conditions)==c] for c in CONDITIONS],tick_labels=['Blindfolded','Eyes open'])
    axes[1,0].set(ylabel='Residual',title='Residuals by condition')
    people_order=sorted(set(people))
    axes[1,1].bar(np.arange(len(people_order)),[np.std(resid[np.asarray(people)==p],ddof=1) for p in people_order],color='#438c9c')
    axes[1,1].set(xlabel='Coded participant index (not independent trial)',ylabel='Within-person residual SD',title='Residual spread across participants')
    fig.suptitle(feature+' | filter-only EEG; diagnostics are not artifact validation',fontsize=11)
    fig.savefig(path,dpi=110,bbox_inches='tight')
    plt.close(fig)


def adjust_terms(rows):
    for family,size in PLAN['families'].items():
        members=[r for r in rows if r['family']==family]
        if len(members)!=size:
            raise ValueError('Incorrect planned EEG family size')
        values=np.array([1 if r['p_raw']=='' else r['p_raw'] for r in members])
        bh=false_discovery_control(values,method='bh'); by=false_discovery_control(values,method='by')
        for row,a,b in zip(members,bh,by,strict=True):
            missing=row['p_raw']==''
            row.update(family_size=size,adjustment_input=1 if missing else row['p_raw'],
                       p_bh='' if missing else float(a),p_by='' if missing else float(b),
                       bh_significant=False if missing else bool(a<.05),by_significant=False if missing else bool(b<.05))


def load_inputs(active):
    pointer=json.loads(active.read_text(encoding='utf-8'))
    if pointer['active_policy_id']!='all_collected_trials_v1' or pointer['quality_flags_exclude_trials']:
        raise ValueError('Expected all-data policy')
    summary_path=active.parent/pointer['analysis_dataset']
    if sha(summary_path)!=pointer['analysis_dataset_summary_sha256']:
        raise ValueError('Dataset summary changed')
    summary=json.loads(summary_path.read_text(encoding='utf-8'))
    root=summary_path.parent
    for name in ('predictors_private.csv','analysis_metadata_private.csv','dataset_schema.json'):
        if sha(root/name)!=summary['output_sha256'][name]:
            raise ValueError('Dataset input changed')
    metadata=read_csv(root/'analysis_metadata_private.csv')
    predictors=read_csv(root/'predictors_private.csv')
    expected=[f'delta_{name}' for name in FEATURES]
    schema=json.loads((root/'dataset_schema.json').read_text(encoding='utf-8'))
    lookup={r['trial_id']:r for r in predictors}
    if len(metadata)!=352 or len(lookup)!=352 or len(predictors)!=352 or len({r['trial_id'] for r in metadata})!=352 or set(lookup)!={r['trial_id'] for r in metadata}:
        raise ValueError('Missing/duplicate model trial IDs')
    if schema['primary_predictor_columns']!=expected or set(predictors[0])!={'trial_id',*expected}:
        raise ValueError('Unexpected EEG response schema')
    matrix=np.array([[float(lookup[r['trial_id']][key]) for key in expected] for r in metadata])
    if not np.isfinite(matrix).all():
        raise ValueError('Non-finite responses; no silent trial exclusions')
    people={r['participant_id'] for r in metadata}
    cells={(r['participant_id'],r['condition'],r['object_code']) for r in metadata}
    if len(people)!=22 or cells!={(p,c,f'O{n:02d}') for p in people for c in CONDITIONS for n in range(1,9)}:
        raise ValueError('Incomplete repeated-measure coverage')
    return metadata,matrix,expected,summary_path


def run(active,report_path,output):
    if output.exists() and any(output.iterdir()):
        raise ValueError('Mixed-model output is not empty; choose a new --output')
    metadata,values,features,summary_path=load_inputs(active)
    frame,x,names,terms,families=design(metadata)
    people=frame['participant_id'].to_numpy(); conditions=frame['condition'].to_numpy()
    output.mkdir(parents=True,exist_ok=True); (output/'diagnostics').mkdir()
    config=dict(PLAN,statsmodels_version=statsmodels.__version__,numpy_version=np.__version__,scipy_version=scipy.__version__,
                pandas_version=pd.__version__,patsy_version=patsy.__version__,dataset_summary_sha256=sha(summary_path),
                report_sha256=sha(report_path),code_sha256=sha(Path(__file__)),design_rank=32,design_columns=names,
                term_columns=terms,term_families=families)
    (output/'mixed_model_plan.json').write_text(json.dumps(config,indent=2)+'\n',encoding='utf-8')
    models=[]; term_rows=[]; coefficients=[]; attempt_rows=[]; residual_rows=[]
    for index,feature in enumerate(features):
        y=values[:,index]
        fit,attempts=fit_model(y,x,people)
        for number,attempt in enumerate(attempts,1):
            attempt_rows.append(dict(feature=feature,attempt=number,**attempt))
        reason=attempts[-1]['reason']
        model=dict(feature=feature,n_trials=352,n_participants=22,design_rank=32,status='not_estimable' if fit is None else 'numerically_estimable',
                   reason=reason,optimizer=attempts[-1]['optimizer'],attempt_count=len(attempts),
                   residual_variance='',random_intercept_variance='',log_likelihood='',
                   residual_skew='',residual_excess_kurtosis='',max_abs_standardized_residual='',
                   condition_residual_variance_ratio='',participant_residual_variance_ratio='',diagnostic_flags='',diagnostic_flagged=False)
        if fit is not None:
            covariance=np.asarray(fit.cov_params())[:32,:32]
            fitted,resid=residuals(fit,x,y,people)
            diag=diagnostics(fitted,resid,people,conditions)
            model.update(diag,residual_variance=float(fit.scale),random_intercept_variance=float(fit.cov_re[0,0]),log_likelihood=float(fit.llf))
            plot_diagnostics(feature,fitted,resid,people,conditions,output/'diagnostics'/f'{feature}.png')
            for row,a,b in zip(metadata,fitted,resid,strict=True):
                residual_rows.append(dict(feature=feature,trial_id=row['trial_id'],participant_id=row['participant_id'],
                    condition=row['condition'],fitted=float(a),residual=float(b)))
        for j,name in enumerate(names):
            estimate=se=lower=upper=''
            if fit is not None:
                estimate=float(fit.fe_params[j]); se=float(np.sqrt(covariance[j,j])); margin=norm.ppf(.975)*se
                lower=float(estimate-margin); upper=float(estimate+margin)
            coefficients.append(dict(feature=feature,coefficient=name,estimate=estimate,standard_error=se,
                ci95_lower_pointwise=lower,ci95_upper_pointwise=upper,status=model['status'],reason=reason))
        for term,indices in terms.items():
            statistic=p=''; term_reason=reason
            if fit is not None:
                try:
                    statistic,p=wald(fit.fe_params,covariance,indices)
                except (ValueError,np.linalg.LinAlgError) as error:
                    term_reason=str(error)
            term_rows.append(dict(feature=feature,term=term,family=families[term],df=len(indices),
                wald_chi2=statistic,p_raw=p,status='not_estimable' if p=='' else 'estimated',reason=term_reason,
                model_diagnostic_flagged=model['diagnostic_flagged'],model_diagnostic_flags=model['diagnostic_flags']))
        models.append(model)
        if (index+1)%10==0:
            print(f'Completed {index+1}/140 EEG models',flush=True)
    adjust_terms(term_rows)
    tables={'model_diagnostics.csv':models,'term_tests.csv':term_rows,'coefficient_estimates.csv':coefficients,
            'fit_attempts.csv':attempt_rows}
    if residual_rows: tables['residuals_private.csv']=residual_rows
    for name,rows in tables.items(): write_csv(output/name,rows,list(rows[0]))
    family_counts={family:dict(planned=size,estimable=sum(r['p_raw']!='' for r in term_rows if r['family']==family),
        bh_significant=sum(r['bh_significant'] for r in term_rows if r['family']==family),
        by_significant=sum(r['by_significant'] for r in term_rows if r['family']==family)) for family,size in PLAN['families'].items()}
    summary=dict(date='2026-11-30',status='factorial_models_numerically_processed_diagnostic_review_required',
        planned_models=140,numerically_estimable_models=sum(r['status']=='numerically_estimable' for r in models),
        not_estimable_models=sum(r['status']=='not_estimable' for r in models),
        diagnostic_flagged_models=sum(r['diagnostic_flagged'] for r in models),
        trials_per_model=352,participants_per_model=22,excluded_trials=0,planned_term_tests=980,families=family_counts,
        artifact_free_certification=False,scientifically_validated_inference=False,ml_run=False,rating_association_models_run=False,
        dataset_summary_sha256=sha(summary_path),code_sha256=sha(Path(__file__)),
        output_sha256={name:sha(output/name) for name in (*tables,'mixed_model_plan.json')},
        diagnostic_plot_sha256={p.name:sha(p) for p in sorted((output/'diagnostics').glob('*.png'))})
    (output/'mixed_model_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    lines=['# EEG object / condition / exploratory gender models','',
        'Date: 2026-11-30. All 352 trials from 22 participants retained for every attempted model. These are filter-only recordings with unresolved artifacts; model convergence does not establish clean data or valid physiological conclusions.','',
        f"Numerically estimable: {summary['numerically_estimable_models']}/140 models. Not estimable: {summary['not_estimable_models']}. Diagnostic flags in {summary['diagnostic_flagged_models']} models. Substantial residual departures restrict inference even when p-values pass correction.",'',
        '## Conditional model outputs (not validated EEG findings)','',
        '| Family | Planned | Estimable | BH < .05 | BY < .05 |', '| --- | ---: | ---: | ---: | ---: |']
    for family,counts in family_counts.items():
        lines.append(f"| {family} | {counts['planned']} | {counts['estimable']} | {counts['bh_significant']} | {counts['by_significant']} |")
    lines += ['', 'Each model has sum-coded object x condition x gender fixed effects and a participant random intercept, fitted by REML. Seven joint Wald chi-square terms produce 980 planned tests. Object contributes one 7-df term per feature; the condition family includes condition and object:condition; the gender family includes gender and every gender interaction. Main terms average equally over other factor levels and must be read alongside interactions.','',
        'Fixed-effect estimates and pointwise normal-Wald 95% intervals retain original feature units. No log transform, response standardisation, outlier removal, quality masking, random-slope model or robust small-sample correction is silently substituted.','',
        '## Diagnostics and failures','',
        '- [Numerical status and residual flags for every model](model_diagnostics.csv)',
        '- [Every optimizer attempt and numerical warning](fit_attempts.csv)',
        '- [All 980 planned joint tests, including N/A positions](term_tests.csv)',
        '- [All fixed-effect estimates and pointwise intervals](coefficient_estimates.csv)',
        '- [Settings, design columns, term membership and source hashes](mixed_model_plan.json)',
        '- [Counts and output hashes](mixed_model_summary.json)','',
        'Residual-versus-fitted, normal Q-Q, condition boxplots and participant residual spread are saved for each estimable model under diagnostics/. Numerical flags describe skew, heavy tails, extreme residuals and variance differences; they are review prompts, not validated assumption tests. Flags do not remove trials or erase significant outputs. Plot generation does not mean every plot has had detailed visual review.','',
        'L-BFGS is attempted first; BFGS retries after an exception, nonconvergence, invalid uncertainty or a failed independent GLS-equation check, using identical data/model. The first v1 run was invalidated when independent checking found 16 apparently converged boundary fits with incorrect fixed effects. This corrected run adds the equation check before accepting a fit; it does not change data, factor coding or model specification. Unresolved numerical failures remain N/A and receive 1 only for their planned BH/BY adjustment positions. No nonsignificant result is relabelled absent or equivalent.','',
        '## Interpretation limits','',
        'Twenty-two independent participants, observational gender, a random-intercept-only covariance structure and asymptotic Wald tests limit certainty. Conditional residuals and random effects are assumed normal with common residual variance and conditional independence; large departures may make model p-values unreliable. BY sensitivity addresses multiplicity dependence, not artifacts, model misspecification or small-sample error.','',
        'Eye state and block order are confounded with condition. Movement and disturbed pre-touch references can alter the response features. These results cannot by themselves be claimed as emotion-specific brain responses, causal visual/gender effects, or ML prediction. EEG-rating association models and ML are not run by this command.','',
        'References: [statsmodels MixedLM](https://www.statsmodels.org/stable/generated/statsmodels.regression.mixed_linear_model.MixedLM.html), [REML and optimizer settings](https://www.statsmodels.org/stable/generated/statsmodels.regression.mixed_linear_model.MixedLM.fit.html).','',
        'Original/filtered signals, matched snapshot and questionnaire analyses are unchanged. Research outputs remain local, not pushed to GitHub.','']
    (output/'EEG_MIXED_MODEL_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('output_sha256','diagnostic_plot_sha256')},indent=2))
    return 0
