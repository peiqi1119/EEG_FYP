"""TactiSense: English-language, local-only Streamlit EEG research prototype."""
import base64
import json
import os
from pathlib import Path
import html

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from tactisense.ingestion.questionnaires import DIMENSIONS, ROOT
from tactisense.app.prototype_app import MAX_FILE, Prototype
from tactisense.ml.prototype_model import LIMITATION
from tactisense.ml.prototype_selected_model import DEFAULT_MODEL, MODEL_LABELS

LABELS = dict(fear='Fear', stress='Stress', relaxation='Relaxation',
              liking='Liking', pleasantness='Pleasantness', comfort='Comfort')
COLORS = ['#F9E8E7', '#FFF0D9', '#DFF2E9', '#F1E4F6', '#F3F0D8', '#E2EBFA']
SYMBOLS = ['◇', 'ϟ', '≈', '♡', '✳', '⌁']
TARGETS = tuple(DIMENSIONS)


@st.cache_resource(show_spinner=False)
def load_engine(model_folder):
    """Cache only the immutable research engine, never uploaded files/results."""
    return Prototype(Path(model_folder))


def clear_result():
    st.session_state.pop('result', None)
    st.session_state.pop('run_error', None)
    st.session_state['show_actual'] = False


def remember(result):
    st.session_state['result'] = result
    st.session_state['history'] = [result, *st.session_state.get('history', [])][:5]
    st.session_state['show_actual'] = False


def restore_result(result):
    clear_result()
    st.session_state['result'] = result
    st.session_state['page'] = 'Prediction studio'


def export_json(result):
    exported = {key: value for key, value in result.items() if key != 'plot'}
    exported['export_note'] = 'No raw recording or waveform included. Research demonstration, not reliable emotion recognition.'
    return json.dumps(exported, ensure_ascii=False, allow_nan=False, indent=2)


def upload_payload(edf, markers, mode, touch, stop, confirmed):
    if edf is None:
        raise ValueError('Choose an EDF recording first.')
    if not 0 < edf.size <= MAX_FILE:
        raise ValueError('The EDF must be nonempty and no larger than 32 MB.')
    text = ''
    if mode == 'markers':
        if markers is None:
            raise ValueError('Choose an event CSV or confirm manual timing.')
        if markers.size > 256*1024:
            raise ValueError('The event CSV must not exceed 256 KB.')
        try:
            text = markers.getvalue().decode('utf-8-sig')
        except UnicodeError:
            raise ValueError('The event CSV must be UTF-8 text.') from None
    return dict(edf=base64.b64encode(edf.getvalue()).decode('ascii'), mode=mode,
                markers=text, touch=touch, stop=stop, confirmed=confirmed)


def run_analysis(engine, example=None, payload=None):
    clear_result()
    try:
        with engine.lock:
            result = engine.demo(example) if example is not None else engine.upload(payload)
        remember(result)
    except ValueError as error:
        st.session_state['run_error'] = str(error)
    except Exception:
        st.session_state['run_error'] = 'Processing failed. Check the EDF, timing and model bundle. No original files were modified.'


def waveform(result):
    """Render actual filtered samples; scaling and decimation are display-only."""
    plot, timing = result['plot'], result['timing']
    times = np.asarray(plot['times'])
    values = np.asarray(plot['values'])
    fig, ax = plt.subplots(figsize=(11, 4.6))
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#FBFCFE')
    ax.axvspan(times[0], timing['touch_start_seconds'], color='#EAF0FA', alpha=.9)
    ax.axvspan(timing['touch_start_seconds'], times[-1], color='#DFF2E9', alpha=.8)
    for i, channel in enumerate(plot['channels']):
        centered = values[i] - np.median(values[i])
        scale = max(float(np.max(np.abs(centered))), 1e-6)
        ax.plot(times, -i + centered/scale*.38, linewidth=.65,
                color='#418E81' if i % 2 == 0 else '#7D79B7')
    ax.set_yticks(-np.arange(len(values)), labels=plot['channels'], fontsize=8)
    ax.set_xlabel('Recording time (seconds)', fontsize=9, color='#718096')
    ax.set_xlim(times[0], times[-1]); ax.set_ylim(-len(values)+.3, .8)
    ax.tick_params(axis='both', length=0, colors='#718096')
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    try:
        st.pyplot(fig, width='stretch')
    finally:
        plt.close(fig)


def show_result(result):
    st.subheader('Your six rating predictions')
    scope = result['scope']
    if scope == 'held_out_replay':
        st.info('Saved held-out predictions · Same recording and timing as the study. Scores replay participant-held-out predictions from the matching preprocessing and model, not full-data training fits.')
    elif scope == 'training_file_modified_timing':
        st.warning('Training-file demonstration · This recording was used for training, but its timing has changed. This is not an independent test.')
    else:
        st.warning('Unmatched file · Calculated with the full-data demo model. A new file does not prove a new participant or independent validation.')
    if result.get('post_hoc_selection'):
        st.warning(result['selection_note'])
    actual = st.checkbox('Compare with actual questionnaire ratings', key='show_actual') if result['actual'] is not None else False
    for row_start in (0, 3):
        columns = st.columns(3)
        for i, column in enumerate(columns, start=row_start):
            key = TARGETS[i]
            value = float(result['predictions'][key])
            actual_html = f'<p class="actual">Questionnaire: {result["actual"][key]:.1f}</p>' if actual else ''
            bar = min(100, max(0, value/5*100))
            with column:
                family = result.get('target_models',{}).get(key,'ridge')
                model_label = html.escape(MODEL_LABELS.get(family,family))
                st.html(f'<article class="rating-card" style="background:{COLORS[i]}">'
                        f'<div class="rating-title">{LABELS[key]} <span>{SYMBOLS[i]}</span></div>'
                        f'<div class="rating-model">{model_label}</div>'
                        f'<div class="rating-number">{value:.2f}<small> / 5</small></div>'
                        f'<div class="rating-track"><i style="width:{bar}%"></i></div>'
                        f'{actual_html}</article>')
    st.caption('Continuous 0–5 rating scale · Raw predictions are not clipped · Scores are not probabilities.')
    st.download_button('Download result JSON', export_json(result),
                       file_name='tactisense-result-'+result['created_utc'][:10]+'.json',
                       mime='application/json', on_click='ignore', key='download_result')
    with st.expander(f'Processing details & quality notes ({len(result["warnings"])})'):
        for warning in result['warnings']:
            st.write('• '+warning)
        t = result['timing']
        st.caption(f'Reference {t["reference_start_seconds"]:.3f}–{t["touch_start_seconds"]:.3f} s · '
                   f'Touch {t["touch_start_seconds"]:.3f}–{t["touch_end_seconds"]:.3f} s · {result["timing_source"]}')
        processing=result['signal'].get('preprocessing',{})
        if processing.get('processing_id')=='ocular_only_rank_v1':
            st.caption('Preprocessing: '+processing['status']+' · Eye candidates only · Muscle components retained · No trial exclusion or artifact-free certification.')
        else:
            st.caption('Filter-only preprocessing · No artifact repair or automatic exclusion.')
        st.caption(f'Model {result["model_id"]} · Raw peak-to-peak maximum: {result["signal"]["max_raw_peak_to_peak_uv"]:.1f} µV.')


def workspace(engine, status):
    model_label = html.escape(status.get('model_family','Research demo'))
    st.html('<section class="hero"><div><div class="eyebrow">TOUCH → SIGNAL → INSIGHT</div>'
            '<h1>A touch of data.<br><span>Six new perspectives.</span></h1>'
            '<p>Explore EEG and subjective ratings, one recording at a time.</p>'
            f'<div class="hero-tags">14 channels &nbsp; · &nbsp; 128 Hz &nbsp; · &nbsp; {model_label}</div>'
            '</div><div class="touch-art" aria-hidden="true">✋<small>α · β · θ</small></div></section>')
    st.caption('Research demo only: predictive value is limited and processed EEG may still contain artifacts.')
    if status.get('ocular_svr'):
        st.caption('SVR for all six ratings · 1–45 Hz filter → average reference → guarded eye-candidate processing.')
    if status.get('svr_only_preview'):
        st.info('SVR-only preview · Six SVR models, one per rating. The original mixed-model bundle is preserved.')
    left, right = st.columns([.85, 1.25], gap='large')
    with left:
        with st.container(border=True):
            st.markdown('#### 01 / Start with a recording')
            edf = st.file_uploader('EEG recording (.edf)', type=['edf'], key='edf_file',
                                   max_upload_size=32, on_change=clear_result,
                                   help='Continuous 128 Hz EDF; the 14 study channels in microvolts; maximum 600 seconds.')
            timing_mode = st.radio('Touch timing', ['Event CSV', 'Manual confirmation'],
                                   horizontal=True, key='timing_mode', on_change=clear_result)
            markers = None; touch = 4.; stop = 14.; confirmed = False
            if timing_mode == 'Event CSV':
                markers = st.file_uploader('Event markers (.csv)', type=['csv'], key='marker_file',
                                           on_change=clear_result, max_upload_size=1)
                st.caption('type / latency columns · Seconds · One touch and one stop · Maximum 256 KB.')
            else:
                a, b = st.columns(2)
                touch = a.number_input('Touch starts (s)', min_value=0., value=4., step=.1,
                                        key='touch_time', on_change=clear_result)
                stop = b.number_input('Touch stops (s)', min_value=0., value=14., step=.1,
                                       key='stop_time', on_change=clear_result)
                confirmed = st.checkbox('I confirm these times apply to this recording.',
                                        key='timing_confirmed', on_change=clear_result)
                st.caption('Reference: up to 4 s before touch, at least 3 s. Touch: at least 6 s. Use 4–14 s only for confirmed no-marker study trials.')
            ready = edf is not None and (markers is not None if timing_mode == 'Event CSV' else confirmed)
            if st.button('Analyze & predict ↗', type='primary', width='stretch',
                         disabled=not ready, key='analyze'):
                with st.spinner('Reading EEG, applying preprocessing and extracting features…'):
                    try:
                        payload = upload_payload(edf, markers, 'markers' if timing_mode == 'Event CSV' else 'manual', touch, stop, confirmed)
                    except ValueError as error:
                        clear_result(); st.session_state['run_error'] = str(error)
                    else:
                        run_analysis(engine, payload=payload)
            st.divider()
            examples = {row['id']: row['label'] for row in status['examples']}
            example = st.selectbox('Or explore a held-out example', list(examples),
                                   format_func=examples.get, key='example')
            if status.get('ocular_svr'):
                st.caption('These examples had the lowest average error across the six ratings. See Research performance for results across all trials.')
            if st.button('Try a held-out example →', width='stretch', key='run_example'):
                with st.spinner('Loading the original held-out prediction…'):
                    run_analysis(engine, example=example)
    with right:
        with st.container(border=True):
            st.markdown('#### 02 / A closer look at the signal')
            result = st.session_state.get('result')
            if result is None:
                st.html('<div class="signal-placeholder"><span>⌁</span><h3>Your signal starts here</h3>'
                        '<p>Analyze a recording or try an example.</p></div>')
            else:
                waveform(result)
                st.caption('Blue: pre-touch reference · Green: touch · Independently scaled channels · Display-only downsampling.')
                metrics = st.columns(4)
                for column, label, value in zip(metrics, ['Channels', 'Sample rate', 'Touch', 'Features'],
                                                ['14', '128 Hz', f'{result["timing"]["touch_end_seconds"]-result["timing"]["touch_start_seconds"]:.2f} s', '140']):
                    column.metric(label, value)
    if st.session_state.get('run_error'):
        st.error(st.session_state['run_error'])
    if st.session_state.get('result'):
        show_result(st.session_state['result'])


def performance(status):
    st.title('Performance, without the hype.')
    st.write('Previously saved leave-one-participant-out evaluation across 22 participants. Lower error is better.')
    st.warning('EEG adds limited predictive value. These results do not establish reliable emotion detection.')
    if status.get('post_hoc_selection'):
        st.warning(status['selection_note'])
    if status.get('ocular_svr'):
        st.info('Matched model comparison · All three models use the same ocular-only features, 352 trials and participant-separated folds. The app uses SVR for all six ratings.')
    metric=st.radio('Error metric', ['MAE','RMSE'], horizontal=True, key='performance_metric')
    rows = []
    for dimension in DIMENSIONS:
        row = {'Rating': LABELS[dimension]}
        selected = status.get('target_models',{}).get(dimension,'ridge')
        row['App model'] = MODEL_LABELS[selected]
        for model, label in [('ridge', 'Ridge'), ('svr','SVR'), ('random_forest','Random Forest'), ('dummy_mean', 'Training mean'), ('dummy_median', 'Training median')]:
            score = next(r for r in status['performance'] if r['dimension'] == dimension and r['model'] == model)
            row[label+' '+metric] = float(score[metric.lower()+'_mean'])
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
    st.caption(('MAE is mean absolute error.' if metric=='MAE' else 'RMSE gives greater weight to large errors.')+
               ' Errors are in rating points, averaged equally across participants; not confidence scores for an uploaded file.')
    with st.expander('How to interpret this evaluation', expanded=True):
        st.write('Each original outer test leaves out one participant completely; parameter tuning occurs only within the other participants. The displayed errors describe those individual models.')
        if status.get('ocular_svr'):
            st.write('SVR had the lowest six-target mean MAE in the fixed ocular-only Ridge/SVR/Random Forest comparison. Random Forest had lower overall RMSE and the lowest Liking MAE. The small differences do not establish reliable prediction or independent validation of the final choice.')
            st.write('Ocular processing keeps muscle-labelled components and uses explicit CAR-only fallbacks when removal is not supported or exceeds safety limits. No trials are excluded. Candidate labels are experimental, not artifact ground truth.')
        elif status.get('svr_only_preview'):
            st.write('This preview uses SVR for all six ratings. The table shows the original fixed-family SVR held-out errors alongside the other models and benchmarks, not newly evaluated preview performance. The all-SVR choice was made after reviewing existing results and is not independently validated.')
        elif status.get('post_hoc_selection'):
            st.write('The selected app configuration uses SVR for Fear, Stress, Relaxation and Pleasantness, and Random Forest for Liking and Comfort. These family assignments were chosen after inspecting the original comparison, not inside each outer training fold. Do not interpret their combined replay as an independently validated selection procedure.')
        else:
            st.write('The configured model is the legacy fixed-family Ridge demonstration baseline, not the post-comparison per-target selection.')
        st.write('For unmatched uploads, the application uses separately refitted all-data models with participant-group parameter tuning. A new file does not establish a new participant or external validation. No unfamiliar-object or external-population validation has been completed.')
        st.write('The targets are continuous ratings. MAE, RMSE, R² and rank correlation are relevant; classification accuracy, precision, recall and F1 do not directly apply.')


def history_view():
    st.title('This session, at a glance.')
    st.caption('Up to five successful results in this Streamlit session. Not permanently saved; download results you want to keep.')
    records = st.session_state.get('history', [])
    if st.button('Clear session history', disabled=not records):
        st.session_state['history'] = []; records = []
    if not records:
        st.info('Analyze a recording or try an example to begin.')
    for index, result in enumerate(records):
        with st.container(border=True):
            title = 'Held-out replay' if result['scope'] == 'held_out_replay' else 'File prediction'
            st.markdown(f'#### {title}')
            st.caption(result['created_utc']+' · '+result['scope'])
            st.write(' · '.join(f'{LABELS[d]} {result["predictions"][d]:.2f}' for d in DIMENSIONS))
            st.button('View result →', key=f'restore_{index}',
                      on_click=restore_result, args=(result,))
            st.download_button('Download JSON', export_json(result),
                               file_name=f'tactisense-session-{index+1}.json', mime='application/json',
                               on_click='ignore', key=f'export_{index}')


def main():
    st.set_page_config(page_title='TactiSense | EEG Research Studio', page_icon='🧠', layout='wide')
    st.html((ROOT/'prototype/streamlit.css').read_text(encoding='utf-8'))
    st.session_state.setdefault('history', [])
    with st.sidebar:
        st.markdown('## 🧠 TactiSense')
        st.caption('EEG RESEARCH STUDIO')
        page = st.radio('Your workspace', ['Prediction studio', 'Research performance', 'Session history'], key='page')
        st.success('Local-only processing')
        st.caption('No cloud upload. Original recordings stay unchanged.')
        with st.expander('Quick start & privacy'):
            st.write('1. Try a held-out example, or choose an EDF.\n2. Add event markers or confirm timing.\n3. Analyze, explore and download your scores.')
            st.write('Uploads use temporary local copies, removed after processing. Session results stay in memory; downloads contain no raw waveform. Do not publish private recordings or this local server.')
        st.caption('Offline prototype · Not a clinical tool · No live device connection')
    try:
        engine = load_engine(os.environ.get('EEG_PROTOTYPE_MODEL', str(DEFAULT_MODEL)))
        status = engine.status()
    except Exception:
        st.error('The private model or frozen research data could not be loaded. Prepare the model bundle and verify the local study files before starting.')
        st.stop()
    if st.session_state.get('active_model_id') != status.get('model_id'):
        clear_result()
        st.session_state['history']=[]
        st.session_state['active_model_id']=status.get('model_id')
    st.caption('RESEARCH SPACE / '+page.upper()+'  ·  MODEL READY')
    if page == 'Prediction studio':
        workspace(engine, status)
    elif page == 'Research performance':
        performance(status)
    else:
        history_view()
    st.divider()
    st.caption('TactiSense / EEG FYP · '+LIMITATION)


if __name__ == '__main__':
    main()
