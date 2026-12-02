"""Questionnaire condition and exploratory gender tests; no EEG selection."""

from itertools import combinations, islice
from math import comb
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import rankdata

from tactisense.preprocessing.eeg_all_data import sha
from tactisense.ingestion.eeg_audit import read_csv, write_csv
from tactisense.analysis.eeg_rq1 import OBJECTS, adjust_family, build_blocks, signed_rank, valid_values
from tactisense.ingestion.questionnaires import CONDITIONS, DIMENSIONS


PLAN=dict(analysis='Subjective condition and exploratory gender comparisons',alpha=.05,
    condition_family_size=48,gender_family_size=96,
    condition_test='Two-sided paired Wilcoxon statistic with tie-preserving sign permutations',
    condition_pairing='Participant ID + object code + rating dimension, never trial position across conditions',
    condition_direction='Blindfolded minus eyes-open; positive matched rank-biserial means higher blindfolded',
    gender_test='Two-sided Mann-Whitney female U with participant-label permutation preserving group sizes',
    gender_direction='Female minus male; rank-biserial = 2 * U_female / (n_female * n_male) - 1',
    gender_interpretation='Exploratory distribution/relative-order comparison; not generally a median-only test',
    ties='Average ranks; condition drops zero differences from ranks only, not dataset',
    all_zero_condition='p=1; rank-biserial N/A because rank denominator is zero',
    gender_constant='Retain and run label permutations; all tied pooled ratings give p=1 and rank-biserial=0',
    permutation_exact_max_assignments=100000,permutation_random_resamples=100000,batch=4096,seed=42,
    condition_seed='SeedSequence([42, 3, object_index, dimension_index])',
    gender_seed='SeedSequence([42, 4, condition_index, object_index, dimension_index])',
    gender_sampling='Each random label assignment shuffles distinct participant indices independently, then selects first n_female indices; no replacement within assignment',
    two_sided_p='Twice smaller inclusive tail, clipped at 1; Monte Carlo tails use (b+1)/(B+1)',
    correction='BH separately over all 48 condition positions and all 96 gender positions; no gating on RQ1 or raw p',
    nonestimable='N/A with reason; input 1 only at adjustment position, not as estimated p',
    origin='Existing FYP I report Sections 3.11.4-3.11.7; settings recorded before run, not a preregistration',
    caveats='Condition confounds blindfolding, eye state and block order; gender groups are observational and small',
    eeg_quality_exclusion=False,ml_run=False)


def mann_whitney_labels(female,male,seed,max_assignments=100000,resamples=100000,batch=4096):
    female,male=valid_values(female,1),valid_values(male,1)
    if min(max_assignments,resamples,batch)<1:
        raise ValueError('Invalid permutation settings')
    nf,nm=len(female),len(male)
    pooled=np.concatenate([female,male])
    doubled=np.rint(2*rankdata(pooled,method='average')).astype(np.int64)
    observed=int(doubled[:nf].sum())
    u=(observed-nf*(nf+1))/2
    assignments=comb(nf+nm,nf)
    exact=assignments<=max_assignments
    count=assignments if exact else resamples
    rng=np.random.default_rng(seed)
    iterator=combinations(range(nf+nm),nf) if exact else None
    lower=upper=0
    for start in range(0,count,batch):
        size=min(batch,count-start)
        if exact:
            selected=np.asarray(list(islice(iterator,size)),dtype=int)
        else:
            # Each row is an independent random partition of participant indices.
            selected=rng.permuted(np.tile(np.arange(nf+nm),(size,1)),axis=1)[:,:nf]
        sampled=doubled[selected].sum(axis=1)
        lower+=int(np.sum(sampled<=observed))
        upper+=int(np.sum(sampled>=observed))
    p=min(1.,2*min(lower/count,upper/count)) if exact else min(1.,2*min((lower+1)/(count+1),(upper+1)/(count+1)))
    effect=2*u/(nf*nm)-1
    if not 0<=u<=nf*nm or not -1<=effect<=1:
        raise ValueError('Invalid Mann-Whitney statistic/effect')
    return dict(n_female=nf,n_male=nm,u_female=float(u),u_male=float(nf*nm-u),p_raw=float(p),
                rank_biserial=float(effect),female_median=float(np.median(female)),male_median=float(np.median(male)),
                median_difference_descriptive=float(np.median(female)-np.median(male)),
                pooled_constant=bool(np.all(pooled==pooled[0])),
                permutation_mode='exact_label_assignments' if exact else 'monte_carlo_label_assignments',
                possible_label_assignments=assignments,permutation_assignments=count,
                tail_lower=lower,tail_upper=upper,status='estimated',reason='')


def gender_cohort(rows,people):
    labels={}
    for row in rows:
        p=row['participant_id']; gender=row['gender']
        if gender not in ('female','male') or (p in labels and labels[p]!=gender):
            raise ValueError('Missing/inconsistent gender labels')
        labels[p]=gender
    if set(labels)!=set(people) or sum(v=='female' for v in labels.values())!=11 or sum(v=='male' for v in labels.values())!=11:
        raise ValueError('Expected confirmed 11 female and 11 male participants')
    return np.array([labels[p]=='female' for p in people])


def analyse(rows):
    people,blocks=build_blocks(rows)
    female=gender_cohort(rows,people)
    condition_rows=[]; gender_rows=[]
    for oi,obj in enumerate(OBJECTS):
        for di,dimension in enumerate(DIMENSIONS):
            before=blocks[('blindfolded',dimension)][:,oi]
            after=blocks[('eyes_open',dimension)][:,oi]
            result=signed_rank(before,after,np.random.SeedSequence([42,3,oi,di]))
            condition_rows.append(dict(object_code=obj,dimension=dimension,direction='blindfolded minus eyes_open',
                seed_components=f'42,3,{oi},{di}',blindfolded_median=float(np.median(before)),
                eyes_open_median=float(np.median(after)),**result))
    for ci,condition in enumerate(CONDITIONS):
        for oi,obj in enumerate(OBJECTS):
            for di,dimension in enumerate(DIMENSIONS):
                values=blocks[(condition,dimension)][:,oi]
                result=mann_whitney_labels(values[female],values[~female],np.random.SeedSequence([42,4,ci,oi,di]))
                gender_rows.append(dict(condition=condition,object_code=obj,dimension=dimension,direction='female minus male',
                                         seed_components=f'42,4,{ci},{oi},{di}',**result))
        print(f'Completed exploratory gender comparisons: {condition}',flush=True)
    adjust_family(condition_rows,48)
    adjust_family(gender_rows,96)
    return condition_rows,gender_rows


def run(active,report_path,output):
    if output.exists() and any(output.iterdir()):
        raise ValueError('Condition/gender output is not empty; choose a new --output')
    pointer=json.loads(active.read_text(encoding='utf-8'))
    if pointer['active_policy_id']!='all_collected_trials_v1' or pointer['quality_flags_exclude_trials']:
        raise ValueError('Expected all-data policy; subjective ratings must not be EEG-gated')
    summary_path=active.parent/pointer['analysis_dataset']
    if sha(summary_path)!=pointer['analysis_dataset_summary_sha256']:
        raise ValueError('Dataset summary changed')
    upstream=json.loads(summary_path.read_text(encoding='utf-8'))
    subjective_path=summary_path.parent/'subjective_private.csv'
    if sha(subjective_path)!=upstream['output_sha256']['subjective_private.csv']:
        raise ValueError('Subjective snapshot changed')
    rows=read_csv(subjective_path)
    people,_=build_blocks(rows)
    gender_cohort(rows,people)
    output.mkdir(parents=True,exist_ok=True)
    config=dict(PLAN,report_sha256=sha(report_path),dataset_summary_sha256=sha(summary_path),
                subjective_sha256=sha(subjective_path),code_sha256=sha(Path(__file__)),
                reused_rq1_code_sha256=sha(Path(__file__).parent/'eeg_rq1.py'),
                numpy_version=np.__version__,scipy_version=scipy.__version__)
    (output/'condition_gender_plan.json').write_text(json.dumps(config,indent=2)+'\n',encoding='utf-8')
    condition_rows,gender_rows=analyse(rows)
    write_csv(output/'condition_results.csv',condition_rows,list(condition_rows[0]))
    write_csv(output/'gender_results.csv',gender_rows,list(gender_rows[0]))
    summary=dict(date='2026-11-30',status='subjective_condition_gender_complete',trials=352,participants=22,
        female_participants=11,male_participants=11,excluded_trials=0,
        condition_tests=48,condition_bh_significant=sum(r['bh_significant'] for r in condition_rows),
        condition_exact=sum(r['permutation_mode']=='exact_sign_assignments' for r in condition_rows),
        condition_monte_carlo=sum(r['permutation_mode']=='monte_carlo_sign_assignments' for r in condition_rows),
        condition_all_zero=sum(r['permutation_mode']=='all_zero' for r in condition_rows),
        gender_tests=96,gender_bh_significant=sum(r['bh_significant'] for r in gender_rows),
        gender_exact=sum(r['permutation_mode']=='exact_label_assignments' for r in gender_rows),
        gender_monte_carlo=sum(r['permutation_mode']=='monte_carlo_label_assignments' for r in gender_rows),
        gender_pooled_constant=sum(r['pooled_constant'] for r in gender_rows),
        eeg_inference_run=False,ml_run=False,artifact_free_certification=False,
        dataset_summary_sha256=sha(summary_path),subjective_sha256=sha(subjective_path),
        output_sha256={name:sha(output/name) for name in ('condition_gender_plan.json','condition_results.csv','gender_results.csv')})
    (output/'condition_gender_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    lines=['# Questionnaire condition and exploratory gender comparisons','',
        'Date: 2026-11-30. All 352 trials from 22 participants remain included. These tests use questionnaire ratings only; no EEG quality flag removes a response.','',
        '## Blindfolded versus eyes-open','',
        f"{summary['condition_bh_significant']} of 48 comparisons have BH-adjusted p < 0.05 within the predefined 48-test family. Each comparison uses 22 same-person, same-object pairs, aligned by object identity rather than presentation position.",
        'Positive matched-pairs rank-biserial means higher blindfolded ratings; negative means higher eyes-open ratings. The reported median paired difference is descriptive, not the signed-rank null.','',
        f"Exact sign-permutation comparisons: {summary['condition_exact']}; 100,000-resample comparisons: {summary['condition_monte_carlo']}; all-zero pairs: {summary['condition_all_zero']}. Zero differences are omitted only from ranks, not deleted from the study.",'',
        '## Female versus male (exploratory)','',
        f"{summary['gender_bh_significant']} of 96 comparisons have BH-adjusted p < 0.05 within the separate 96-test family. Each comparison uses 11 female and 11 male participants for one object and condition.",
        'Mann-Whitney U and rank-biserial describe distribution/relative ordering. Positive rank-biserial means female ratings tend higher. A median-only interpretation additionally requires comparable distribution shapes. A nonsignificant finding is not proof that genders are equivalent.','',
        f"Label-permutation comparisons: {summary['gender_exact']} exact, {summary['gender_monte_carlo']} with 100,000 random assignments. Pooled-constant comparisons retained: {summary['gender_pooled_constant']}.",'',
        '## Complete results','',
        '- [All 48 condition comparisons](condition_results.csv)', '- [All 96 exploratory gender comparisons](gender_results.csv)',
        '- [Settings, directions, seeds and source checksums](condition_gender_plan.json)',
        '- [Counts and output checksums](condition_gender_summary.json)','',
        'Raw/BH p-values, effect sizes, sample counts, permutation modes/counts and tail counts are retained for every planned comparison, not just significant ones. No family is filtered using RQ1 or its own unadjusted results.','',
        '## Methods and limitations','',
        'The existing report Sections 3.11.4-3.11.7 guide the analyses. Settings were saved before this run, not preregistered. Average ranks preserve ties. At most 100,000 assignments are enumerated exactly; otherwise 100,000 random assignments use reproducible test-specific seed-42-derived streams. Two-sided p-values double the smaller inclusive tail, capped at 1; random-resampling tails use the plus-one correction. Gender permutations shuffle participant labels while holding group sizes fixed, never pairing unrelated participants or reassigning individual trial rows.','',
        'The paired signed-rank null requires symmetric paired differences. Gender-label exchangeability under the null is an assumption, not evidence of random recruitment. Small observational groups, ordinal/tied ratings and Monte Carlo uncertainty limit conclusions. BH applies separately under its dependence assumptions, not as a study-wide guarantee. Non-estimable results would be N/A with correction-position input 1 only.','',
        'Blindfolding, eye state and block order change together, so condition differences cannot isolate a causal visual effect. Gender comparisons are exploratory and cannot establish biological causes. None of these results establishes EEG differences, valid artifact correction or ML prediction. EEG signal-quality concerns remain unresolved.','',
        'References: [SciPy signed ranks](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html), [Mann-Whitney U](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html), [permutation conventions](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html).','',
        'Original data, matched snapshot and earlier RQ1 results are unchanged. New research outputs remain local, not pushed to GitHub.','']
    (output/'CONDITION_GENDER_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(summary,indent=2))
    return 0
