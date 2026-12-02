"""Explicit all-data secondary OLS / participant-CRV3 sensitivity analysis."""

import json
from pathlib import Path
import warnings

import numpy as np
import scipy
from scipy.stats import f, t
import statsmodels
from statsmodels.regression.linear_model import OLS

from tactisense.preprocessing.eeg_all_data import sha
from tactisense.ingestion.eeg_audit import read_csv,write_csv
from tactisense.analysis.eeg_mixed_models import PLAN as PRIMARY_PLAN,adjust_terms,design,load_inputs,valid_covariance


PLAN=dict(method='Secondary OLS factorial means with participant-cluster CRV3 uncertainty',
    status='Exploratory sensitivity; user agreed to additional check after explanation',
    fixed_effects=PRIMARY_PLAN['fixed_effects'],random_intercept=False,
    response='All 140 original-scale EEG touch-minus-reference features; no response transform',
    cov_type='cluster-crv3',use_correction=True,df_correction=True,use_t=True,
    clusters='22 participants, each contributing all 16 trials',
    term_test='Joint F with original term rank and 21 denominator degrees of freedom',
    intervals='Pointwise 95% t(21), not multiplicity-adjusted',
    family_sizes=PRIMARY_PLAN['families'],correction='Full-family BH and BY .05, separately from original run',
    covariance_check='Finite symmetric covariance and nonnegative diagonals; do not require full rank 32 with 22 clusters. Each tested term must have positive definite restricted covariance.',
    rank_failures='N/A without pseudoinverse/reduced hypothesis; input 1 only at adjustment position',
    independent_check='Direct (I-H_gg)^-1 residual-block sandwich, multiplied by (G-1)/G, compared with library CRV3',
    jackknife_interpretation='Library covariance internally computes leave-one-cluster fits; no participant/trial is permanently excluded from the full-sample estimate',
    no_artifact_repair=True,no_quality_exclusion=True,no_feature_selection=True,
    limitations='Only 22 independent clusters; robust uncertainty does not repair contaminated mean estimates or prove model/EEG validity',
    primary_preserved=True,preregistered=False)


def block_crv3(y,x,people):
    """Independent residual-block implementation, not delete-cluster fits."""
    y=np.asarray(y,dtype=float); x=np.asarray(x,dtype=float); people=np.asarray(people)
    if y.ndim!=1 or x.ndim!=2 or len(y)!=len(x) or len(y)!=len(people) or not np.isfinite(y).all() or not np.isfinite(x).all():
        raise ValueError('Invalid full-sample data')
    if np.linalg.matrix_rank(x)!=x.shape[1] or len(set(people))<2:
        raise ValueError('Rank deficient design or fewer than two clusters')
    bread=np.linalg.inv(x.T@x)
    beta=np.linalg.solve(x.T@x,x.T@y)
    residual=y-x@beta
    meat=np.zeros_like(bread)
    for person in sorted(set(people)):
        mask=people==person; block=x[mask]
        leverage=np.eye(int(mask.sum()))-block@bread@block.T
        if np.linalg.matrix_rank(leverage)!=len(leverage):
            raise ValueError('Cluster leverage correction is singular')
        corrected=np.linalg.solve(leverage,residual[mask])
        score=block.T@corrected
        meat+=np.outer(score,score)
    count=len(set(people))
    covariance=(count-1)/count * (bread@meat@bread)
    return beta,covariance


def fit_secondary(y,x,people):
    if np.ptp(y)==0:
        raise ValueError('Constant response; uncertainty not estimable')
    original=OLS(y,x,missing='raise').fit()
    robust=original.get_robustcov_results(cov_type='cluster-crv3',groups=np.asarray(people),
        use_correction=True,df_correction=True,use_t=True)
    df=len(set(people))-1
    if int(robust.df_resid_inference)!=df or not robust.use_t:
        raise ValueError('Unexpected cluster reference degrees of freedom')
    expected_beta,expected_cov=block_crv3(y,x,people)
    covariance=np.asarray(robust.cov_params())
    scale=max(float(np.std(y)),1e-12)
    if not np.allclose(robust.params,expected_beta,rtol=1e-7,atol=1e-9*scale):
        raise ValueError('OLS point estimates fail independent check')
    cov_scale=max(float(np.max(np.abs(expected_cov))),1e-30)
    if not np.isfinite(covariance).all() or np.any(np.diag(covariance)<0) or not np.allclose(covariance,covariance.T,rtol=1e-8,atol=1e-10*cov_scale):
        raise ValueError('Invalid cluster covariance')
    if not np.allclose(covariance,expected_cov,rtol=1e-6,atol=1e-9*cov_scale):
        raise ValueError('CRV3 fails independent residual-block check')
    return robust,covariance,float(np.max(np.abs(robust.params-expected_beta))),float(np.max(np.abs(covariance-expected_cov)))


def term_f(beta,covariance,indices,df_denom):
    b=np.asarray(beta)[indices]; v=covariance[np.ix_(indices,indices)]
    if not valid_covariance(v):
        raise ValueError('Restricted covariance singular/invalid; hypothesis not reduced')
    q=float(b@np.linalg.solve(v,b))
    if not np.isfinite(q) or q < -1e-10 or df_denom<1:
        raise ValueError('Invalid term statistic/reference')
    statistic=max(q,0)/len(indices)
    return statistic,float(f.sf(statistic,len(indices),df_denom))


def comparison(primary,secondary):
    p={(r['feature'],r['term']):r for r in primary}
    if len(p)!=len(primary) or len(secondary)!=len(primary) or set(p)!={(r['feature'],r['term']) for r in secondary}:
        raise ValueError('Primary/secondary term membership differs')
    rows=[]
    for row in secondary:
        old=p[(row['feature'],row['term'])]
        if old['family']!=row['family']:
            raise ValueError('Primary/secondary correction family differs')
        state='both_estimable'
        if old['p_raw']=='' and row['p_raw']=='': state='neither_estimable'
        elif old['p_raw']=='': state='primary_not_estimable'
        elif row['p_raw']=='': state='sensitivity_not_estimable'
        rows.append(dict(feature=row['feature'],term=row['term'],family=row['family'],comparison_status=state,
            primary_p_raw=old['p_raw'],sensitivity_p_raw=row['p_raw'],primary_p_bh=old['p_bh'],sensitivity_p_bh=row['p_bh'],
            primary_p_by=old['p_by'],sensitivity_p_by=row['p_by'],
            primary_bh_significant=str(old['bh_significant'])=='True',sensitivity_bh_significant=row['bh_significant'],
            primary_by_significant=str(old['by_significant'])=='True',sensitivity_by_significant=row['by_significant'],
            primary_residual_flags=old['model_diagnostic_flags']))
    return rows


def family_comparison(rows):
    result={}
    for family,size in PLAN['family_sizes'].items():
        subset=[r for r in rows if r['family']==family]
        if len(subset)!=size: raise ValueError('Comparison family size differs')
        both=[r for r in subset if r['comparison_status']=='both_estimable']
        counts=dict(planned=size,both_estimable=len(both),primary_na=sum(r['primary_p_raw']=='' for r in subset),
                    sensitivity_na=sum(r['sensitivity_p_raw']=='' for r in subset))
        for correction in ('bh','by'):
            a=f'primary_{correction}_significant'; b=f'sensitivity_{correction}_significant'
            counts.update({f'primary_{correction}':sum(r[a] for r in subset),
                f'sensitivity_{correction}':sum(r[b] for r in subset),
                f'retained_{correction}':sum(r[a] and r[b] for r in both),
                f'not_retained_{correction}':sum(r[a] and not r[b] for r in both),
                f'primary_significant_sensitivity_na_{correction}':sum(r[a] and r['sensitivity_p_raw']=='' for r in subset),
                f'additional_on_shared_{correction}':sum(not r[a] and r[b] for r in both),
                f'sensitivity_significant_primary_na_{correction}':sum(r[b] and r['primary_p_raw']=='' for r in subset)})
        result[family]=counts
    return result


def run(active,output):
    if output.exists() and any(output.iterdir()):
        raise ValueError('Sensitivity output is not empty; choose a new --output')
    metadata,values,features,dataset_summary=load_inputs(active)
    pointer=json.loads(active.read_text(encoding='utf-8'))
    primary_summary_path=active.parent/pointer['eeg_factorial_summary']
    if sha(primary_summary_path)!=pointer['eeg_factorial_summary_sha256']:
        raise ValueError('Primary summary changed')
    primary_summary=json.loads(primary_summary_path.read_text(encoding='utf-8'))
    primary=primary_summary_path.parent
    for name,digest in primary_summary['output_sha256'].items():
        if sha(primary/name)!=digest: raise ValueError('Primary output changed')
    if primary_summary['dataset_summary_sha256']!=sha(dataset_summary):
        raise ValueError('Primary dataset differs')
    primary_tests=read_csv(primary/'term_tests.csv')
    primary_coefficients=read_csv(primary/'coefficient_estimates.csv')
    coef_lookup={(r['feature'],r['coefficient']):r for r in primary_coefficients}
    frame,x,names,terms,families=design(metadata)
    people=frame['participant_id'].to_numpy(); df=len(set(people))-1
    output.mkdir(parents=True,exist_ok=True)
    config=dict(PLAN,proposal_sha256=sha(primary/'SENSITIVITY_PLAN.md'),
        primary_summary_sha256=sha(primary_summary_path),dataset_summary_sha256=sha(dataset_summary),
        code_sha256=sha(Path(__file__)),reused_primary_code_sha256=sha(Path(__file__).parent/'eeg_mixed_models.py'),
        statsmodels_version=statsmodels.__version__,numpy_version=np.__version__,scipy_version=scipy.__version__,
        design_columns=names,term_columns=terms,df_denom=df)
    (output/'sensitivity_settings.json').write_text(json.dumps(config,indent=2)+'\n',encoding='utf-8')
    model_rows=[]; coefficient_rows=[]; term_rows=[]; covariances=[]
    for index,feature in enumerate(features):
        y=values[:,index]; fit=None; reason=''; messages=[]; covariance=np.full((32,32),np.nan)
        beta_error=cov_error=primary_difference=''
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                fit,covariance,beta_error,cov_error=fit_secondary(y,x,people)
            except (ValueError,RuntimeError,np.linalg.LinAlgError,FloatingPointError) as error:
                reason=f'{type(error).__name__}: {error}'
            messages=[str(w.message) for w in caught]
        covariances.append(covariance)
        old_rows=[coef_lookup[(feature,name)] for name in names]
        if fit is not None and all(r['estimate']!='' for r in old_rows):
            primary_difference=float(np.max(np.abs(fit.params-np.array([float(r['estimate']) for r in old_rows]))))
        model_rows.append(dict(feature=feature,n_trials=352,n_participants=22,n_columns=32,
            status='estimated' if fit is not None else 'not_estimable',reason=reason,
            covariance_rank='' if fit is None else int(np.linalg.matrix_rank(covariance)),
            independent_beta_max_difference=beta_error,independent_covariance_max_difference=cov_error,
            primary_coefficient_max_difference=primary_difference,warnings=' | '.join(dict.fromkeys(messages))))
        for j,name in enumerate(names):
            old=old_rows[j]; estimate=se=lo=hi=ratio=''
            if fit is not None:
                estimate=float(fit.params[j]); se=float(np.sqrt(covariance[j,j])); margin=float(t.ppf(.975,df)*se)
                lo=estimate-margin; hi=estimate+margin
                if old['standard_error']!='' and float(old['standard_error'])>0: ratio=se/float(old['standard_error'])
            coefficient_rows.append(dict(feature=feature,coefficient=name,estimate=estimate,standard_error=se,
                ci95_lower_pointwise=lo,ci95_upper_pointwise=hi,df_reference=df,
                primary_estimate=old['estimate'],primary_standard_error=old['standard_error'],
                primary_ci95_lower_pointwise=old['ci95_lower_pointwise'],primary_ci95_upper_pointwise=old['ci95_upper_pointwise'],
                standard_error_ratio_sensitivity_to_primary=ratio,status='estimated' if fit is not None else 'not_estimable',reason=reason))
        for term,indices in terms.items():
            statistic=p=''; term_reason=reason
            if fit is not None:
                try:
                    statistic,p=term_f(fit.params,covariance,indices,df)
                    restriction=np.eye(32)[indices]
                    reference=fit.wald_test(restriction,use_f=True,scalar=True)
                    if (not np.isclose(reference.statistic,statistic,rtol=1e-7,atol=1e-10)
                        or not np.isclose(reference.pvalue,p,rtol=1e-7,atol=1e-12)
                        or reference.df_num!=len(indices) or reference.df_denom!=df):
                        raise ValueError('Joint F/reference-distribution check failed')
                except (ValueError,np.linalg.LinAlgError) as error:
                    statistic=p=''; term_reason=str(error)
            term_rows.append(dict(feature=feature,term=term,family=families[term],df=len(indices),df_denom=df,
                                  f_statistic=statistic,p_raw=p,status='estimated' if p!='' else 'not_estimable',reason=term_reason))
        if (index+1)%20==0: print(f'Checked {index+1}/140 sensitivity models',flush=True)
    adjust_terms(term_rows)
    comparisons=comparison(primary_tests,term_rows)
    counts=family_comparison(comparisons)
    tables={'sensitivity_models.csv':model_rows,'sensitivity_coefficients.csv':coefficient_rows,
            'sensitivity_term_tests.csv':term_rows,'primary_sensitivity_comparison.csv':comparisons}
    for name,rows in tables.items(): write_csv(output/name,rows,list(rows[0]))
    np.savez_compressed(output/'covariance_private.npz',features=np.array(features),columns=np.array(names),
                        covariance=np.stack(covariances),design=x)
    summary=dict(date='2026-11-30',status='secondary_sensitivity_complete_not_artifact_validated',
        trials_per_model=352,participants=22,planned_models=140,estimated_models=sum(r['status']=='estimated' for r in model_rows),
        not_estimable_models=sum(r['status']=='not_estimable' for r in model_rows),
        planned_term_tests=980,estimable_term_tests=sum(r['p_raw']!='' for r in term_rows),excluded_trials=0,
        primary_models_with_coefficient_comparison=sum(r['primary_coefficient_max_difference']!='' for r in model_rows),
        maximum_primary_coefficient_difference=max((r['primary_coefficient_max_difference'] for r in model_rows if r['primary_coefficient_max_difference']!=''),default=None),
        families=counts,artifact_repair=False,scientifically_validated_inference=False,
        primary_summary_sha256=sha(primary_summary_path),dataset_summary_sha256=sha(dataset_summary),
        eeg_rating_models_run=False,ml_run=False,
        output_sha256={name:sha(output/name) for name in (*tables,'sensitivity_settings.json','covariance_private.npz')})
    # Verify old outputs again before declaring this new result complete.
    if sha(primary_summary_path)!=pointer['eeg_factorial_summary_sha256']:
        raise ValueError('Primary changed during secondary run')
    for name,digest in primary_summary['output_sha256'].items():
        if sha(primary/name)!=digest: raise ValueError('Primary output changed during run')
    (output/'sensitivity_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    lines=['# Extra EEG check: do the findings depend on the uncertainty calculation?','',
        'All 352 trials and all 140 EEG features were kept. The original mixed-model analysis is unchanged. This is a separately agreed exploratory sensitivity check, not a replacement, artifact repair or preregistered analysis.','',
        '## What changed','',
        'The original calculation assumed a participant random intercept with common residual variance. This check estimates the same factorial mean design with OLS and participant-cluster CRV3 uncertainty. It keeps each person\'s observations together when estimating uncertainty and allows heterogeneous/within-person error dependence under cluster assumptions. Different participants must still be independent.','',
        f"Estimated sensitivity models: {summary['estimated_models']}/140; not estimable: {summary['not_estimable_models']}. All 22 participants and 352 trials contribute to each attempted full-sample model. The library uses leave-one-participant fits internally to calculate CRV3, not to permanently exclude anyone.",'',
        '## Comparison of corrected outputs','',
        '| Family | Original BH | Sensitivity BH | Original BH findings retained | Sensitivity BH, original N/A | Original BY | Sensitivity BY |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for family,c in counts.items():
        lines.append(f"| {family} | {c['primary_bh']} | {c['sensitivity_bh']} | {c['retained_bh']} | {c['sensitivity_significant_primary_na_bh']} | {c['primary_by']} | {c['sensitivity_by']} |")
    lines += ['', 'These counts describe conditional statistical outputs, not established brain effects. A result that changes status is sensitive to the analysis assumptions; agreement only supports stability to this specific check. New sensitivity outputs cannot erase an original N/A model, and nonsignificance does not prove equivalence. Full comparisons include disagreements, null results and failures.','',
        f"Point coefficients were compared for {summary['primary_models_with_coefficient_comparison']} accepted original models; maximum absolute difference was {summary['maximum_primary_coefficient_difference']}. This is a property checked for this balanced dataset, not assumed for other designs. Uncertainty and reference distributions still differ.",'',
        '## Verification and files','',
        'Every accepted OLS estimate and CRV3 covariance is checked against an independent block-leverage sandwich calculation. Every joint term is checked against the library F test with the planned contrast rank and 21 denominator degrees of freedom. Only term-specific covariance must be nonsingular; the full 32-parameter covariance can be singular with 22 clusters. No hypothesis rank is silently reduced. Coefficient CIs use t(21) and are pointwise, not multiplicity adjusted.','',
        '- [All 140 model statuses](sensitivity_models.csv)', '- [All 980 term tests](sensitivity_term_tests.csv)',
        '- [Complete original-versus-secondary comparison](primary_sensitivity_comparison.csv)',
        '- [Point estimates, uncertainty ratios and CIs](sensitivity_coefficients.csv)',
        '- [Recorded settings and hashes](sensitivity_settings.json)', '- [Counts and checksums](sensitivity_summary.json)','',
        'Full correction families remain 140 / 280 / 560, with BH and BY calculated separately for the secondary analysis. N/A stays N/A, with 1 used only for the adjustment position. No model/feature/covariance variant is selected on the basis of favourable p-values.','',
        '## What remains unresolved','',
        'Only 22 independent participants are available. CRV3 and group-based t/F references do not guarantee exact small-sample inference. Large/artifactual observations can still distort mean estimates; robust uncertainty is not robust cleaning. The original residual flags and EEG artifact concerns are not removed. Visual condition is confounded with eye state and block order; gender is observational. No causal, emotion-specific brain or predictive conclusion follows from these tables alone.','',
        'References: [statsmodels CRV3 and group degrees of freedom](https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLSResults.get_robustcov_results.html), [cluster covariance](https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_cluster.html), [few-cluster cautions](https://cameron.econ.ucdavis.edu/research/Cameron_Miller_JHR_2015.pdf).','',
        'Original data, prior feature/rating snapshot and primary EEG/questionnaire outputs are unchanged. EEG-rating association models and ML remain unrun. New outputs are private/local, not pushed to GitHub.','']
    (output/'SENSITIVITY_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='output_sha256'},indent=2))
    return 0
