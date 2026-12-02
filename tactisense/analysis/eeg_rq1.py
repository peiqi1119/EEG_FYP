"""RQ1 questionnaire object comparisons under the existing report's contract."""

from itertools import combinations
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import false_discovery_control, friedmanchisquare, rankdata

from tactisense.preprocessing.eeg_all_data import sha
from tactisense.ingestion.eeg_audit import read_csv, write_csv
from tactisense.ingestion.questionnaires import CONDITIONS, DIMENSIONS


OBJECTS = [f'O{n:02d}' for n in range(1,9)]
PLAN = dict(analysis='RQ1 subjective object differences',alpha=.05,
    omnibus_family_size=12,pairwise_family_size=336,
    omnibus='Tie-corrected Friedman, chi-square approximation, 7 degrees of freedom',
    omnibus_effect='Kendall W = Q / (n * (k - 1))',
    pairwise='Two-sided Wilcoxon signed-rank statistic with sign-permutation p-values',
    pairwise_direction='Object A minus object B; positive rank-biserial means higher A ratings',
    ties='Average absolute ranks, preserving ties in sign assignments',
    zeros='Exclude zero differences from signed ranks only; do not discard trials from dataset',
    all_zero='p=1, statistic=0, rank-biserial N/A (zero denominator)',
    permutation_exact_max_assignments=100000,permutation_random_resamples=100000,seed=42,batch=4096,
    seed_derivation='SeedSequence([42, condition_index, dimension_index, object_A_index, object_B_index])',
    permutation_two_sided='Twice the smaller inclusive positive-rank-sum tail, clipped at 1; Monte Carlo tails use (b+1)/(B+1)',
    adjustment='BH separately across all 12 omnibus and all 336 pairwise positions, regardless of omnibus outcome',
    nonestimable='Report N/A with reason; use 1 only at its adjustment position, not as estimated p',
    assumption='Independent participants; signed-rank null requires paired differences symmetric about zero',
    origin='Existing FYP I report Sections 3.11.2 and 3.11.7; implementation settings recorded before this run, not a preregistration',
    artifact_gating=False,ratings_are_original_0_to_5=True)


def valid_values(values,ndim):
    result=np.asarray(values,dtype=float)
    if result.ndim!=ndim or not result.size or not np.isfinite(result).all():
        raise ValueError('Expected finite nonempty ratings; no silent omission')
    if np.any((result<0)|(result>5)|(result!=np.floor(result))):
        raise ValueError('Expected original integer 0-5 ratings')
    return result


def omnibus(matrix):
    matrix=valid_values(matrix,2)
    n,k=matrix.shape
    if k!=8:
        raise ValueError('Expected all eight object columns')
    if n<3 or np.all(matrix==matrix[:,[0]]):
        return dict(n_participants=n,statistic='',p_raw='',kendall_w='',status='not_estimable',
                    reason='fewer than three complete blocks' if n<3 else 'degenerate within-participant ranks')
    result=friedmanchisquare(*matrix.T,nan_policy='raise')
    if not np.isfinite([result.statistic,result.pvalue]).all():
        raise ValueError('Unexpected non-finite Friedman result')
    effect=float(result.statistic/(n*(k-1)))
    if not -1e-12<=effect<=1+1e-12:
        raise ValueError('Kendall W outside [0,1]')
    return dict(n_participants=n,statistic=float(result.statistic),p_raw=float(result.pvalue),
                kendall_w=effect,status='estimated',reason='')


def signed_rank(a,b,seed,max_assignments=100000,resamples=100000,batch=4096):
    a,b=valid_values(a,1),valid_values(b,1)
    if a.shape!=b.shape or max_assignments<1 or resamples<1 or batch<1:
        raise ValueError('Invalid paired inputs/permutation settings')
    difference=a-b
    nonzero=difference[difference!=0]
    m=len(nonzero)
    base=dict(n_pairs=len(a),n_nonzero=m,n_zero=len(a)-m,
              median_paired_difference=float(np.median(difference)),
              positive_differences=int(np.sum(difference>0)),negative_differences=int(np.sum(difference<0)))
    if not m:
        return dict(base,statistic=0.,w_positive=0.,w_negative=0.,p_raw=1.,rank_biserial='',
                    permutation_mode='all_zero',permutation_assignments=1,tail_lower=1,tail_upper=1,
                    status='all_zero_no_observed_difference',reason='rank-biserial denominator is zero')
    # Average ranks are integer/half-integer; doubling makes tail comparisons exact.
    ranks=rankdata(np.abs(nonzero),method='average')
    doubled=np.rint(ranks*2).astype(np.int64)
    observed=int(doubled[nonzero>0].sum())
    total=int(doubled.sum())
    assignments=2**m
    exact=assignments<=max_assignments
    count=assignments if exact else resamples
    rng=np.random.default_rng(seed)
    lower=upper=0
    for start in range(0,count,batch):
        size=min(batch,count-start)
        if exact:
            masks=((np.arange(start,start+size,dtype=np.uint64)[:,None] >> np.arange(m,dtype=np.uint64))&1).astype(np.int64)
        else:
            masks=rng.integers(0,2,size=(size,m),dtype=np.int8)
        sampled=masks@doubled
        lower+=int(np.sum(sampled<=observed))
        upper+=int(np.sum(sampled>=observed))
    p=min(1.,2*min(lower/count,upper/count)) if exact else min(1.,2*min((lower+1)/(count+1),(upper+1)/(count+1)))
    return dict(base,statistic=min(observed,total-observed)/2,w_positive=observed/2,w_negative=(total-observed)/2,
                p_raw=float(p),rank_biserial=float((2*observed-total)/total),
                permutation_mode='exact_sign_assignments' if exact else 'monte_carlo_sign_assignments',
                permutation_assignments=count,tail_lower=lower,tail_upper=upper,status='estimated',reason='')


def adjust_family(rows,expected):
    if len(rows)!=expected:
        raise ValueError('Wrong predefined correction-family size')
    p=np.array([1. if r['p_raw']=='' else r['p_raw'] for r in rows],dtype=float)
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError('Invalid p-value')
    adjusted=false_discovery_control(p,method='bh')
    for row,value in zip(rows,adjusted,strict=True):
        row['family_size']=expected
        row['adjustment_input']=1. if row['p_raw']=='' else row['p_raw']
        row['p_bh']='' if row['p_raw']=='' else float(value)
        row['bh_significant']=False if row['p_raw']=='' else bool(value<.05)


def build_blocks(rows):
    people=sorted({r['participant_id'] for r in rows})
    lookup={}
    for row in rows:
        key=(row['participant_id'],row['condition'],row['object_code'])
        if key in lookup:
            raise ValueError('Duplicate participant/condition/object response')
        lookup[key]=row
    expected={(p,c,o) for p in people for c in CONDITIONS for o in OBJECTS}
    if len(people)!=22 or len(rows)!=352 or set(lookup)!=expected:
        raise ValueError('Expected complete 22-person, 352-trial subjective snapshot')
    blocks={}
    for condition in CONDITIONS:
        for dimension in DIMENSIONS:
            values=[[float(lookup[(p,condition,obj)][dimension]) for obj in OBJECTS] for p in people]
            blocks[(condition,dimension)]=valid_values(values,2)
    return people,blocks


def run(active,report_path,output):
    if output.exists() and any(output.iterdir()):
        raise ValueError('RQ1 output is not empty; choose a new --output')
    pointer=json.loads(active.read_text(encoding='utf-8'))
    if pointer['active_policy_id']!='all_collected_trials_v1' or pointer['quality_flags_exclude_trials']:
        raise ValueError('Expected all-data policy; no EEG-gated subjective selection')
    summary_path=active.parent/pointer['analysis_dataset']
    if sha(summary_path)!=pointer['analysis_dataset_summary_sha256']:
        raise ValueError('Dataset summary changed')
    summary=json.loads(summary_path.read_text(encoding='utf-8'))
    subjective_path=summary_path.parent/'subjective_private.csv'
    if sha(subjective_path)!=summary['output_sha256']['subjective_private.csv']:
        raise ValueError('Subjective snapshot changed')
    rows=read_csv(subjective_path)
    people,blocks=build_blocks(rows)
    omnibus_rows=[]; pair_rows=[]
    output.mkdir(parents=True,exist_ok=True)
    config=dict(PLAN,report_sha256=sha(report_path),numpy_version=np.__version__,scipy_version=scipy.__version__,
                subjective_sha256=sha(subjective_path),dataset_summary_sha256=sha(summary_path),code_sha256=sha(Path(__file__)))
    (output/'rq1_plan.json').write_text(json.dumps(config,indent=2)+'\n',encoding='utf-8')
    for ci,condition in enumerate(CONDITIONS):
        for di,dimension in enumerate(DIMENSIONS):
            matrix=blocks[(condition,dimension)]
            omnibus_rows.append(dict(condition=condition,dimension=dimension,test='Friedman',df=7,
                                       **omnibus(matrix)))
            for ai,bi in combinations(range(8),2):
                seed=np.random.SeedSequence([42,ci,di,ai,bi])
                result=signed_rank(matrix[:,ai],matrix[:,bi],seed)
                pair_rows.append(dict(condition=condition,dimension=dimension,object_a=OBJECTS[ai],object_b=OBJECTS[bi],
                                      direction='A minus B',seed_components=f'42,{ci},{di},{ai},{bi}',**result))
        print(f'Completed {condition}: six omnibus tests and 168 planned pairs',flush=True)
    adjust_family(omnibus_rows,12)
    adjust_family(pair_rows,336)
    write_csv(output/'friedman_results.csv',omnibus_rows,list(omnibus_rows[0]))
    write_csv(output/'object_pair_results.csv',pair_rows,list(pair_rows[0]))
    counts=dict(date='2026-11-30',status='rq1_complete',participants=len(people),trials=len(rows),excluded_trials=0,
        omnibus_tests=12,omnibus_estimable=sum(r['p_raw']!='' for r in omnibus_rows),
        omnibus_bh_significant=sum(r['bh_significant'] for r in omnibus_rows),
        planned_pairs=336,pairwise_bh_significant=sum(r['bh_significant'] for r in pair_rows),
        exact_pairs=sum(r['permutation_mode']=='exact_sign_assignments' for r in pair_rows),
        monte_carlo_pairs=sum(r['permutation_mode']=='monte_carlo_sign_assignments' for r in pair_rows),
        all_zero_pairs=sum(r['permutation_mode']=='all_zero' for r in pair_rows),
        eeg_analysis_run=False,ml_run=False,artifact_free_certification=False,
        dataset_summary_sha256=sha(summary_path),subjective_sha256=sha(subjective_path),
        output_sha256={name:sha(output/name) for name in ('rq1_plan.json','friedman_results.csv','object_pair_results.csv')})
    (output/'rq1_summary.json').write_text(json.dumps(counts,indent=2)+'\n',encoding='utf-8')
    lines=['# RQ1: questionnaire differences across eight objects','',
        'Date: 2026-11-30. All 352 questionnaire trials from 22 participants retained. Six dimensions analysed separately within each condition; participants, not trial rows, are the independent blocks. EEG quality flags did not gate these responses.','',
        '## Overall object comparisons','',
        f"{counts['omnibus_bh_significant']} of 12 Friedman tests have BH-adjusted p < 0.05 within the predefined 12-test family. This indicates evidence that ratings differ among objects, not that every object differs from every other object.",'',
        '| Condition | Rating | Friedman Q | Kendall W | Raw p | BH p |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for row in omnibus_rows:
        fmt=lambda key:'N/A' if row[key]=='' else f'{row[key]:.5g}'
        lines.append(f"| {row['condition']} | {row['dimension']} | {fmt('statistic')} | {fmt('kendall_w')} | {fmt('p_raw')} | {fmt('p_bh')} |")
    lines += ['', '## Planned paired comparisons','',
        f"All 336 planned object pairs were tested regardless of omnibus results. {counts['pairwise_bh_significant']} have BH-adjusted p < 0.05 within the separate 336-test family. Exact sign assignments: {counts['exact_pairs']}; 100,000-resample Monte Carlo: {counts['monte_carlo_pairs']}; all-zero differences: {counts['all_zero_pairs']}.",'',
        'Use [the complete pairwise table](object_pair_results.csv), including nonsignificant and all-zero results. Object A minus B defines the direction; positive matched-pairs rank-biserial means higher A ratings. Median paired differences are descriptive, not the signed-rank null being tested.','',
        '## Methods and limitations','',
        'The existing report plan (Sections 3.11.2 and 3.11.7) was followed. Settings and source checksums were written before this run in [rq1_plan.json](rq1_plan.json); this is not a preregistration and descriptive charts were already examined.','',
        'Friedman uses average ranks, tie correction and the chi-square approximation (22 complete blocks, eight objects). Kendall W is Q / (22 x 7). Degenerate rankings are reported N/A; they receive 1 only at their correction position.','',
        'Signed ranks omit zero differences but do not remove questionnaire trials from the dataset. Average ranks are preserved under sign permutations. At most 100,000 sign assignments are enumerated exactly; otherwise 100,000 random assignments use a deterministic per-comparison stream derived from seed 42. Two-sided p is twice the smaller inclusive tail, clipped at 1; Monte Carlo tails use (count+1)/(100000+1). Monte Carlo p-values have sampling uncertainty. All-zero differences give p=1 and an undefined rank-biserial effect, not missing data.','',
        'Wilcoxon signed-rank interpretation requires symmetric paired differences under its null. Discrete 0-5 responses, ties, subjective reporting and finite sample size limit interpretation. BH results apply within each named family under its dependence assumptions, not as one study-wide guarantee. Significant object associations do not prove causal effects or EEG prediction. No condition/gender tests, EEG inferential models or ML were run here. EEG artifact concerns remain unresolved and should not be inferred away from questionnaire results.','',
        '- [All 12 omnibus results](friedman_results.csv)', '- [All 336 pairwise results and effect directions](object_pair_results.csv)',
        '- [Counts and output checksums](rq1_summary.json)', '',
        'Primary implementation references: [SciPy Friedman](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.friedmanchisquare.html), [Wilcoxon assumptions and ties](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html), [permutation tails](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html), [BH adjustment](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.false_discovery_control.html).','',
        'Original Word files, ratings, EEG signals and matched snapshot are unchanged. Research results remain local, not pushed to GitHub.','']
    (output/'RQ1_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(counts,indent=2))
    return 0
