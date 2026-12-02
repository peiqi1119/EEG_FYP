"""Descriptive tables/charts only, preserving the complete matched snapshot."""

from collections import Counter, defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from tactisense.preprocessing.eeg_all_data import sha
from tactisense.ingestion.eeg_audit import EEG_CHANNELS, read_csv, write_csv
from tactisense.features.eeg_features import BANDS, FEATURES
from tactisense.ingestion.questionnaires import CONDITIONS, DIMENSIONS


COLORS = ('#7354ce', '#e68642')
CONDITION_LABELS = ('Blindfolded', 'Eyes open')


def describe(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Expected nonempty finite observations; no omission/imputation')
    q1,median,q3 = np.quantile(values,[.25,.5,.75],method='linear')
    return dict(n=len(values),mean=float(values.mean()),median=float(median),q1=float(q1),q3=float(q3),
                iqr=float(q3-q1),sample_sd=float(values.std(ddof=1)) if len(values)>1 else '',
                minimum=float(values.min()),maximum=float(values.max()))


def participant_means(values, people):
    values = np.asarray(values,dtype=float)
    if values.ndim not in (1,2) or len(values)!=len(people) or not len(values) or not np.isfinite(values).all():
        raise ValueError('Invalid participant-level inputs')
    groups = defaultdict(list)
    for value,person in zip(values,people,strict=True):
        groups[person].append(value)
    return np.asarray([np.mean(groups[p],axis=0) for p in sorted(groups)])


def keyed(rows):
    result = {row['trial_id']:row for row in rows}
    if len(result)!=len(rows):
        raise ValueError('Duplicate trial IDs')
    return result


def load_inputs(active):
    pointer = json.loads(active.read_text(encoding='utf-8'))
    if pointer['active_policy_id']!='all_collected_trials_v1' or pointer['quality_flags_exclude_trials']:
        raise ValueError('Expected active all-data policy')
    summary_path = active.parent/pointer['analysis_dataset']
    if sha(summary_path)!=pointer['analysis_dataset_summary_sha256']:
        raise ValueError('Dataset summary changed')
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    if summary['trials']!=352 or summary['excluded_trials'] or not summary['ratings_joined']:
        raise ValueError('Expected complete matched snapshot')
    for name,digest in summary['output_sha256'].items():
        if sha(summary_path.parent/name)!=digest:
            raise ValueError('Dataset output checksum changed')
    root = summary_path.parent
    targets = keyed(read_csv(root/'targets_private.csv'))
    metadata_rows = read_csv(root/'analysis_metadata_private.csv')
    metadata = keyed(metadata_rows)
    feature_path = active.parent/pointer['features']
    if sha(feature_path)!=pointer['features_sha256'] or sha(feature_path)!=summary['snapshot_input_sha256']['features']:
        raise ValueError('Feature checksum changed')
    feature_rows = keyed(read_csv(feature_path))
    if set(targets)!=set(metadata) or set(targets)!=set(feature_rows) or len(targets)!=352:
        raise ValueError('Trial coverage differs')
    columns = [f'{period}_{feature}' for period in ('reference','touch','delta') for feature in FEATURES]
    ids = [row['trial_id'] for row in metadata_rows]
    ratings = np.array([[float(targets[i][d]) for d in DIMENSIONS] for i in ids])
    eeg = np.array([[float(feature_rows[i][key]) for key in columns] for i in ids])
    if not np.isfinite(ratings).all() or not np.isfinite(eeg).all() or np.any((ratings<0)|(ratings>5)|(ratings!=np.floor(ratings))):
        raise ValueError('Invalid features/targets; no omission/imputation')
    cells = {(r['participant_id'],r['condition'],r['object_code']) for r in metadata_rows}
    people = {r['participant_id'] for r in metadata_rows}
    if len(people)!=22 or cells!={(p,c,f'O{n:02d}') for p in people for c in CONDITIONS for n in range(1,9)}:
        raise ValueError('Incomplete participant/object/condition coverage')
    for row in metadata_rows:
        if row['gender'] not in ('female','male') or row['amplitude_flag_in_any_scenario'] not in ('True','False'):
            raise ValueError('Unexpected metadata category')
        if row['timing_source'] not in ('actual_markers','investigator_confirmed_nominal_fallback'):
            raise ValueError('Unexpected timing category')
    return metadata_rows,ratings,eeg,summary_path,feature_path


def groups(metadata):
    for condition in CONDITIONS:
        for obj in ['all_objects',*[f'O{n:02d}' for n in range(1,9)]]:
            for gender in ('all','female','male'):
                indices = [i for i,row in enumerate(metadata) if row['condition']==condition
                           and (obj=='all_objects' or row['object_code']==obj)
                           and (gender=='all' or row['gender']==gender)]
                if not indices:
                    raise ValueError('Empty expected descriptive group')
                yield dict(condition=condition,object_code=obj,gender=gender),indices


def make_tables(metadata,ratings,eeg):
    rating_rows,eeg_rows,distributions,quality = [],[],[],[]
    for group,indices in groups(metadata):
        people = [metadata[i]['participant_id'] for i in indices]
        rvalues = participant_means(ratings[indices],people)
        evalues = participant_means(eeg[indices],people)
        base = dict(group,n_trials=len(indices),n_participants=len(set(people)),
                    aggregation='participant mean across eight objects' if group['object_code']=='all_objects'
                    else 'one trial per participant for this object/condition')
        for j,dimension in enumerate(DIMENSIONS):
            rating_rows.append(dict(base,dimension=dimension,**describe(rvalues[:,j])))
            for score in range(6):
                count = int(np.sum(ratings[indices,j]==score))
                distributions.append(dict(group,dimension=dimension,score=score,count=count,
                    n_trials=len(indices),percentage=100*count/len(indices),
                    unit='trial rating; pooled repeated measures when all_objects'))
        for j in range(eeg.shape[1]):
            period = ('reference','touch','delta')[j//140]
            channel = EEG_CHANNELS[(j%140)//10]
            band = BANDS[((j%140)//2)%5][0]
            power = ('absolute','relative')[j%2]
            units = 'microvolts squared' if power=='absolute' else ('fraction-point difference' if period=='delta' else 'fraction')
            eeg_rows.append(dict(base,period=period,channel=channel,band=band,power=power,units=units,
                                 **describe(evalues[:,j])))
        warned = sum(metadata[i]['amplitude_flag_in_any_scenario']=='True' for i in indices)
        nominal = sum(metadata[i]['timing_source']=='investigator_confirmed_nominal_fallback' for i in indices)
        reference = [(int(metadata[i]['touch_start_sample'])-int(metadata[i]['reference_start_sample']))/128 for i in indices]
        touch = [(int(metadata[i]['touch_end_sample'])-int(metadata[i]['touch_start_sample']))/128 for i in indices]
        quality.append(dict(group,n_trials=len(indices),n_participants=len(set(people)),
                            trials_with_amplitude_warning=warned,trials_without_this_warning=len(indices)-warned,
                            nominal_timing_trials=nominal,actual_marker_trials=len(indices)-nominal,
                            reference_seconds_min=min(reference),reference_seconds_median=float(np.median(reference)),
                            reference_seconds_max=max(reference),touch_seconds_min=min(touch),
                            touch_seconds_median=float(np.median(touch)),touch_seconds_max=max(touch),
                            excluded_trials=0,artifact_free_certification=False))
    return rating_rows,eeg_rows,distributions,quality


def save_figure(fig,path):
    fig.savefig(path,dpi=160,bbox_inches='tight',facecolor='#fbfaff')
    plt.close(fig)


def plot_ratings(rating_rows,distributions,output):
    fig,axes = plt.subplots(2,3,figsize=(14,8),constrained_layout=True)
    for ax,dimension in zip(axes.flat,DIMENSIONS,strict=True):
        for condition,label,color in zip(CONDITIONS,CONDITION_LABELS,COLORS,strict=True):
            selected = [r for r in rating_rows if r['condition']==condition and r['gender']=='all'
                        and r['object_code']!='all_objects' and r['dimension']==dimension]
            x = np.arange(1,9)
            ax.plot(x,[r['median'] for r in selected],marker='o',color=color,label=label)
            ax.fill_between(x,[r['q1'] for r in selected],[r['q3'] for r in selected],color=color,alpha=.13)
        ax.set(title=dimension.title(),xlabel='Object code',ylabel='Rating (0-5)',xticks=np.arange(1,9),ylim=(-.15,5.15))
        ax.grid(alpha=.15)
    axes.flat[0].legend(fontsize=9)
    fig.suptitle('Ratings by object | median and IQR, 22 participants per condition/object\nShading is spread, not a confidence interval; no significance tests',fontsize=13)
    save_figure(fig,output/'ratings_by_object.png')
    fig,axes = plt.subplots(2,3,figsize=(13,8),constrained_layout=True)
    for ax,dimension in zip(axes.flat,DIMENSIONS,strict=True):
        for offset,gender,color in ((-.17,'female','#b65f9f'),(.17,'male','#438c9c')):
            selected = [next(r for r in rating_rows if r['condition']==c and r['gender']==gender
                             and r['object_code']=='all_objects' and r['dimension']==dimension) for c in CONDITIONS]
            y = np.array([r['median'] for r in selected])
            ax.errorbar(np.arange(2)+offset,y,yerr=[y-[r['q1'] for r in selected],[r['q3'] for r in selected]-y],
                        fmt='o',capsize=5,color=color,label=gender.title())
        ax.set(title=dimension.title(),xticks=[0,1],xticklabels=CONDITION_LABELS,ylim=(-.15,5.15),
               ylabel='Participant mean rating (0-5)')
        ax.grid(alpha=.15)
    axes.flat[0].legend(fontsize=9)
    fig.suptitle('Gender overview | median and IQR of each person\'s eight-object average\n11 participants per gender; repeated trials are not independent subjects',fontsize=13)
    save_figure(fig,output/'ratings_by_gender.png')
    fig,axes = plt.subplots(2,3,figsize=(13,8),constrained_layout=True)
    for ax,dimension in zip(axes.flat,DIMENSIONS,strict=True):
        for k,(condition,label,color) in enumerate(zip(CONDITIONS,CONDITION_LABELS,COLORS,strict=True)):
            selected = [r for r in distributions if r['condition']==condition and r['gender']=='all'
                        and r['object_code']=='all_objects' and r['dimension']==dimension]
            ax.bar(np.arange(6)+(k-.5)*.36,[r['count'] for r in selected],width=.36,color=color,label=label)
        ax.set(title=dimension.title(),xlabel='Rating',ylabel='Trial count',xticks=np.arange(6))
    axes.flat[0].legend(fontsize=9)
    fig.suptitle('Rating distributions | 176 trials per condition, from 22 people\nCounts describe repeated trial responses, not 176 independent participants',fontsize=13)
    save_figure(fig,output/'rating_distributions.png')


def plot_eeg(metadata,eeg,output):
    # Columns: period x channel x band x power. Average channels for overview
    # only, then average objects within each participant, never vice versa.
    shaped = eeg.reshape(len(eeg),3,14,5,2)
    for power,power_index in (('absolute',0),('relative',1)):
        fig,axes = plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
        for ax,condition,label in zip(axes,CONDITIONS,CONDITION_LABELS,strict=True):
            indices = [i for i,r in enumerate(metadata) if r['condition']==condition]
            participant_values = participant_means(shaped[indices,:,:, :,power_index].mean(axis=2).reshape(len(indices),15),
                                                    [metadata[i]['participant_id'] for i in indices]).reshape(22,3,5)
            for period,name,color,offset in ((0,'Reference','#438c9c',-.08),(1,'Touch','#e68642',.08)):
                q1,med,q3 = np.quantile(participant_values[:,period,:],[.25,.5,.75],axis=0,method='linear')
                if power=='relative':
                    q1,med,q3 = q1*100,med*100,q3*100
                ax.errorbar(np.arange(5)+offset,med,yerr=[med-q1,q3-med],fmt='o-',color=color,capsize=4,label=name)
            ax.set(title=label,xticks=np.arange(5),xticklabels=[b[0].title() for b in BANDS],
                   ylabel='Absolute power (microvolts squared, log scale)' if power=='absolute' else 'Relative power (%)')
            if power=='absolute':
                ax.set_yscale('log')
            ax.grid(alpha=.15)
            ax.legend()
        fig.suptitle(f'EEG {power} power | median and IQR across 22 participants\nEach person averaged over 14 channels and eight objects; filter-only, not artifact-clean',fontsize=12)
        save_figure(fig,output/f'eeg_{power}_before_during.png')
    matrices = []
    for condition in CONDITIONS:
        indices = [i for i,r in enumerate(metadata) if r['condition']==condition]
        values = participant_means(shaped[indices,2,:,:,1].reshape(len(indices),70),
                                   [metadata[i]['participant_id'] for i in indices])
        matrices.append(np.median(values,axis=0).reshape(14,5)*100)
    limit = max(float(np.max(np.abs(matrices))),1e-12)
    fig,axes = plt.subplots(1,2,figsize=(10,7),constrained_layout=True)
    for ax,matrix,label in zip(axes,matrices,CONDITION_LABELS,strict=True):
        chart=ax.imshow(matrix,cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto')
        ax.set(title=label,xticks=np.arange(5),xticklabels=[b[0].title() for b in BANDS],
               yticks=np.arange(14),yticklabels=EEG_CHANNELS)
    fig.colorbar(chart,ax=axes,label='Touch minus reference (percentage points)')
    fig.suptitle('Relative-power changes | median participant-level object average\nNot a significance map or proof of an affective brain response',fontsize=12)
    save_figure(fig,output/'eeg_change_by_channel.png')


def plot_quality(quality,output):
    selected = [next(r for r in quality if r['condition']==c and r['gender']=='all' and r['object_code']=='all_objects') for c in CONDITIONS]
    fig,axes = plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    for ax,a,b,labels,colors in (
        (axes[0],'trials_with_amplitude_warning','trials_without_this_warning',
         ('Amplitude warning in >=1 setting','No such warning (not clean certification)'),('#e68642','#7faeab')),
        (axes[1],'actual_marker_trials','nominal_timing_trials',
         ('Actual markers','Confirmed protocol-based timing'),('#7354ce','#e5b35a'))):
        first=np.array([r[a] for r in selected]); second=np.array([r[b] for r in selected])
        ax.bar(CONDITION_LABELS,first,color=colors[0],label=labels[0])
        ax.bar(CONDITION_LABELS,second,bottom=first,color=colors[1],label=labels[1])
        for i,(x,y) in enumerate(zip(first,second,strict=True)):
            ax.text(i,x/2,str(x),ha='center',va='center')
            if y:
                ax.text(i,x+y/2,str(y),ha='center',va='center')
        ax.set(ylabel='Trials',ylim=(0,200))
        ax.legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.12))
    fig.suptitle('Data-quality overview | all 352 trials remain included\nWarning flags are diagnostics, not validated artifact labels or exclusion decisions',fontsize=12)
    save_figure(fig,output/'data_quality.png')


def run(active,output):
    if output.exists() and any(output.iterdir()):
        raise ValueError('Descriptive output is not empty; choose a new --output')
    metadata,ratings,eeg,summary_path,feature_path = load_inputs(active)
    rating_rows,eeg_rows,distributions,quality = make_tables(metadata,ratings,eeg)
    output.mkdir(parents=True,exist_ok=True)
    tables = {'ratings_summary_private.csv':rating_rows,'eeg_summary_private.csv':eeg_rows,
              'rating_distributions_private.csv':distributions,'quality_summary_private.csv':quality}
    for name,rows in tables.items():
        write_csv(output/name,rows,list(rows[0]))
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
    plot_ratings(rating_rows,distributions,output)
    plot_eeg(metadata,eeg,output)
    plot_quality(quality,output)
    plots = ['ratings_by_object.png','ratings_by_gender.png','rating_distributions.png',
             'eeg_absolute_before_during.png','eeg_relative_before_during.png',
             'eeg_change_by_channel.png','data_quality.png']
    summary = dict(date='2026-11-29',status='descriptives_complete',trials=len(metadata),participants=22,
        excluded_trials=0,charts=len(plots),rating_summary_rows=len(rating_rows),eeg_summary_rows=len(eeg_rows),
        distribution_rows=len(distributions),quality_summary_rows=len(quality),
        trials_with_amplitude_warning=sum(r['amplitude_flag_in_any_scenario']=='True' for r in metadata),
        nominal_timing_trials=sum(r['timing_source']=='investigator_confirmed_nominal_fallback' for r in metadata),
        aggregation='Summary moments across participants; average objects within each participant for all_objects groups. Rating counts are repeated trial responses.',
        quantile_method='NumPy linear interpolation',sd_ddof=1,iqr_is_not_confidence_interval=True,
        artifact_free_certification=False,inferential_tests_run=False,ml_run=False,
        dataset_summary_sha256=sha(summary_path),features_sha256=sha(feature_path),
        code_sha256=sha(Path(__file__)),numpy_version=np.__version__,matplotlib_version=matplotlib.__version__,
        output_sha256={name:sha(output/name) for name in (*tables,*plots)})
    (output/'descriptive_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    report = ['# All-data descriptive overview','',
        'Date: 2026-11-29. All 352 trials from 22 participants retained, with 176 trials per condition. These are summaries, NOT significance tests, effect-size estimates from inferential models, or ML results.','',
        '## Start with the charts','',
        '- [Ratings by object](ratings_by_object.png): median and IQR across 22 people per object/condition.',
        '- [Gender overview](ratings_by_gender.png): median/IQR of each person\'s eight-object average; 11 people per gender.',
        '- [Rating distributions](rating_distributions.png): counts of 176 repeated trial responses per condition, not independent participants.',
        '- [Absolute EEG before/during touch](eeg_absolute_before_during.png): log scale, microvolts squared.',
        '- [Relative EEG before/during touch](eeg_relative_before_during.png): percentage of integrated 1-45 Hz power.',
        '- [Channel/band changes](eeg_change_by_channel.png): percentage-point differences, not percent changes, significant effects or an activation map.',
        '- [Quality and timing overview](data_quality.png): warnings and nominal timing stay visible.','',
        'EEG overview charts first average channel-wise features across the 14 channels, then average objects within each participant, then show the across-participant median/IQR. They are not PSD estimates of an averaged EEG waveform. Reference and touch summaries are separate; their median difference need not equal the median of individual differences. Channel-wise detail is preserved in the CSVs.','',
        '## How to read the tables','',
        'The tables give mean, median, Q1, Q3, IQR, sample SD (ddof=1), min/max and counts. Quartiles use linear interpolation. IQR shows sample spread, NOT a confidence interval. A fractional quartile of ordinal ratings need not be an observed response.','',
        'For object-specific cells, one trial per person contributes. For all_objects groups, each person\'s eight-object mean is calculated first; summary statistics then operate across 22 people (or 11 within gender), rather than treating 176 repeated trials as independent subjects. Distribution counts explicitly describe trial responses. No smoothing, imputation, outlier removal, winsorisation, weighting by quality, or trial exclusion is applied.','',
        '- [Rating summaries](ratings_summary_private.csv)', '- [All 14-channel EEG feature summaries](eeg_summary_private.csv)',
        '- [Rating counts](rating_distributions_private.csv)', '- [Quality, timing and duration summaries](quality_summary_private.csv)',
        '- [Counts, computation settings and checksums](descriptive_summary.json)','',
        '## Current limitations','',
        f"{summary['trials_with_amplitude_warning']} trials have amplitude warnings in at least one exploratory setting; these are not {summary['trials_with_amplitude_warning']} validated unusable trials. All remain included. Filtering alone does not repair artifacts; disturbed reference periods can affect subtraction features.",
        f"{summary['nominal_timing_trials']} trials use investigator-confirmed protocol timing, not actual recorded contact markers. Source-cell checks were automated, not human visual verification.",
        'Do not conclude that an object, gender or condition differs statistically from a chart. Apparent patterns may include artifacts and repeated-measure effects. Object codes are retained without inventing object names. The next stage is a documented inferential plan respecting participant dependence and preprocessing limitations.','',
        'Original signals, feature/rating snapshot and previous diagnostics are unchanged. These local research outputs are private and are not pushed to GitHub.','']
    (output/'DESCRIPTIVE_REPORT.md').write_text('\n'.join(report),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='output_sha256'},indent=2))
    return 0
