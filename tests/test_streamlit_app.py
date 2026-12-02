"""Synthetic Streamlit interaction tests; no participant records required."""
import copy
import json
import re
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import streamlit as st
from streamlit.testing.v1 import AppTest

from tactisense.ingestion.questionnaires import DIMENSIONS, ROOT
from tactisense.app.streamlit_app import export_json, upload_payload
from tactisense.app.streamlit_launcher import serve


def result():
    t = np.linspace(0, 14, 100).tolist()
    return dict(created_utc='2026-12-02T00:00:00+00:00', scope='held_out_replay',
                prediction_source='saved_ridge_loso', model_id='synthetic',
                file_sha256='synthetic', predictions={d:i/2 for i,d in enumerate(DIMENSIONS)},
                actual={d:1. for d in DIMENSIONS}, timing_source='synthetic',
                timing=dict(reference_start_seconds=0., touch_start_seconds=4., touch_end_seconds=14.),
                signal=dict(channels=14, sample_rate_hz=128, feature_count=140,
                            max_raw_peak_to_peak_uv=25., import_warning_count=0),
                plot=dict(times=t,channels=[f'C{i}' for i in range(14)],
                          values=[np.sin(np.asarray(t)+i).tolist() for i in range(14)]),
                warnings=['Synthetic research-only fixture.'])


class StreamlitTests(unittest.TestCase):
    def setUp(self):
        st.cache_resource.clear()
        performance = [dict(dimension=d, model=m, mae_mean=1.2, rmse_mean=1.5)
                       for d in DIMENSIONS for m in ['ridge','svr','random_forest','dummy_mean','dummy_median']]
        self.engine = SimpleNamespace(lock=Lock(),
            status=Mock(return_value=dict(examples=[dict(id='0',label='Blindfolded · O01')], performance=performance)),
            demo=Mock(side_effect=lambda _: copy.deepcopy(result())),
            upload=Mock(side_effect=lambda _: dict(copy.deepcopy(result()),scope='unmatched_file',actual=None)))
        self.patch = patch('tactisense.app.streamlit_app.Prototype', return_value=self.engine)
        self.patch.start()
        self.app = AppTest.from_file(str(ROOT/'streamlit_app.py'), default_timeout=30).run()
        self.assertFalse(self.app.exception)

    def tearDown(self):
        self.patch.stop(); st.cache_resource.clear()

    def demo(self):
        self.app.button(key='run_example').click().run()
        self.assertFalse(self.app.exception)

    def test_initial_english_view_has_guarded_analysis(self):
        self.assertTrue(self.app.button(key='analyze').disabled)
        self.assertEqual(self.app.radio(key='page').value,'Prediction studio')
        self.assertEqual(len(self.app.file_uploader),2)
        self.engine.demo.assert_not_called()

    def test_demo_actual_toggle_and_export(self):
        self.demo()
        self.assertEqual(self.app.session_state['result']['scope'],'held_out_replay')
        self.assertEqual(len(self.app.get('download_button')),1)
        self.app.checkbox(key='show_actual').check().run()
        self.assertFalse(self.app.exception)
        self.assertTrue(self.app.session_state['show_actual'])
        self.engine.demo.assert_called_once_with('0')

    def test_selected_model_cards_and_disclosure_survive_export(self):
        from tactisense.ml.prototype_selected_model import MODEL_BY_TARGET, SELECTION_NOTE
        selected=dict(result(),target_models=MODEL_BY_TARGET,post_hoc_selection=True,
                      selection_note=SELECTION_NOTE,prediction_source='saved_selected_models_loso')
        self.engine.demo.side_effect=lambda _: copy.deepcopy(selected)
        self.demo()
        self.assertTrue(any(SELECTION_NOTE in w.value for w in self.app.warning))
        cards=[e.proto.body for e in self.app.get('html') if 'class="rating-card"' in e.proto.body]
        self.assertEqual(len(cards),6)
        self.assertEqual(sum('class="rating-model">SVR<' in c for c in cards),4)
        self.assertEqual(sum('class="rating-model">Random Forest<' in c for c in cards),2)
        exported=json.loads(export_json(self.app.session_state['result']))
        self.assertEqual(exported['target_models'],MODEL_BY_TARGET)
        self.assertEqual(exported['selection_note'],SELECTION_NOTE)

    def test_performance_page_contains_six_baseline_rows(self):
        self.app.radio(key='page').set_value('Research performance').run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.dataframe[0].value.shape,(6,7))
        self.engine.demo.assert_not_called()

    def test_svr_only_preview_cards_export_and_performance_are_consistent(self):
        from tactisense.ml.prototype_selected_model import SVR_ONLY_BY_TARGET, SVR_ONLY_NOTE
        self.engine.demo.side_effect=lambda _: dict(copy.deepcopy(result()), target_models=SVR_ONLY_BY_TARGET,
            post_hoc_selection=True, selection_note=SVR_ONLY_NOTE, prediction_source='saved_svr_loso')
        self.engine.status.return_value.update(svr_only_preview=True, model_family='SVR only · preview',
            target_models=SVR_ONLY_BY_TARGET, post_hoc_selection=True, selection_note=SVR_ONLY_NOTE)
        self.app.run()
        self.demo()
        cards=[e.proto.body for e in self.app.get('html') if 'class="rating-card"' in e.proto.body]
        self.assertEqual(sum('class="rating-model">SVR<' in c for c in cards),6)
        exported=json.loads(export_json(self.app.session_state['result']))
        self.assertEqual(exported['prediction_source'],'saved_svr_loso')
        self.assertEqual(exported['target_models'],SVR_ONLY_BY_TARGET)
        self.assertEqual(exported['selection_note'],SVR_ONLY_NOTE)
        self.app.radio(key='page').set_value('Research performance').run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.dataframe[0].value['App model'].tolist(),['SVR']*6)
        self.assertTrue(any('SVR for all six ratings' in p.value for p in self.app.markdown))

    def test_history_restore_then_clear(self):
        self.demo()
        self.app.radio(key='page').set_value('Session history').run()
        self.app.button(key='restore_0').click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.radio(key='page').value,'Prediction studio')
        self.app.radio(key='page').set_value('Session history').run()
        next(b for b in self.app.button if b.label=='Clear session history').click().run()
        self.assertEqual(self.app.session_state['history'],[])

    def test_ocular_svr_performance_metric_and_processing_disclosure(self):
        from tactisense.ml.prototype_selected_model import SVR_ONLY_BY_TARGET, OCULAR_SVR_NOTE
        self.engine.status.return_value.update(ocular_svr=True, model_id='ocular',
            model_family='SVR - ocular-only preprocessing', target_models=SVR_ONLY_BY_TARGET,
            post_hoc_selection=True, selection_note=OCULAR_SVR_NOTE)
        self.app.run()
        self.app.radio(key='page').set_value('Research performance').run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.dataframe[0].value['App model'].tolist(), ['SVR']*6)
        self.assertTrue(any('ocular-only features' in value.value for value in self.app.info))
        self.app.radio(key='performance_metric').set_value('RMSE').run()
        self.assertFalse(self.app.exception)
        self.assertIn('SVR RMSE', self.app.dataframe[0].value.columns)
        self.assertTrue(any('Random Forest had lower overall RMSE' in value.value for value in self.app.markdown))

    def test_model_change_clears_stale_results_and_history(self):
        self.demo()
        self.engine.status.return_value['model_id'] = 'new-model'
        self.app.run()
        self.assertNotIn('result', self.app.session_state)
        self.assertEqual(self.app.session_state['history'], [])

    def test_marker_upload_invokes_same_engine_and_hides_actual(self):
        self.app.file_uploader(key='edf_file').set_value(('test.edf',b'synthetic','application/octet-stream')).run()
        self.assertTrue(self.app.button(key='analyze').disabled)
        self.app.file_uploader(key='marker_file').set_value(('events.csv',b'type,latency\ntouch,4\nstop,14\n','text/csv')).run()
        self.assertFalse(self.app.button(key='analyze').disabled)
        self.app.button(key='analyze').click().run()
        self.assertFalse(self.app.exception)
        payload = self.engine.upload.call_args.args[0]
        self.assertEqual(payload['mode'],'markers')
        self.assertIn('touch,4',payload['markers'])
        self.assertEqual(self.app.session_state['result']['scope'],'unmatched_file')
        self.assertFalse(any(c.key=='show_actual' for c in self.app.checkbox))

    def test_manual_confirmation_required_and_changes_clear_result(self):
        self.demo()
        self.app.radio(key='timing_mode').set_value('Manual confirmation').run()
        self.app.file_uploader(key='edf_file').set_value(('test.edf',b'synthetic','application/octet-stream')).run()
        self.assertTrue(self.app.button(key='analyze').disabled)
        self.assertNotIn('result',self.app.session_state)
        self.app.checkbox(key='timing_confirmed').check().run()
        self.assertFalse(self.app.button(key='analyze').disabled)
        self.app.button(key='analyze').click().run()
        self.assertEqual(self.engine.upload.call_args.args[0]['mode'],'manual')
        self.app.number_input(key='stop_time').set_value(16.).run()
        self.assertNotIn('result',self.app.session_state)
        self.assertEqual(len(self.app.session_state['history']),2)

    def test_invalid_csv_and_processing_error_never_leave_stale_scores(self):
        self.demo()
        self.app.file_uploader(key='edf_file').set_value(('test.edf',b'synthetic','application/octet-stream')).run()
        self.app.file_uploader(key='marker_file').set_value(('bad.csv',b'\xff','text/csv')).run()
        self.app.button(key='analyze').click().run()
        self.assertIn('UTF-8',self.app.error[0].value)
        self.assertNotIn('result',self.app.session_state)
        self.engine.upload.assert_not_called()
        self.engine.demo.side_effect = RuntimeError('private source path must not appear')
        self.app.button(key='run_example').click().run()
        self.assertFalse(self.app.exception)
        self.assertIn('Processing failed',self.app.error[0].value)
        self.assertNotIn('private source',self.app.error[0].value)

    def test_session_history_limited_to_five(self):
        from tactisense.app.streamlit_app import remember
        with patch('tactisense.app.streamlit_app.st.session_state',{}):
            for i in range(7):
                remember(dict(index=i))
            from tactisense.app.streamlit_app import st as app_st
            self.assertEqual([r['index'] for r in app_st.session_state['history']],[6,5,4,3,2])


class PayloadAndLauncherTests(unittest.TestCase):
    def test_active_source_and_documentation_are_english(self):
        files = list(ROOT.glob('*.py')) + list(ROOT.glob('*.md'))
        files += list((ROOT/'tactisense').rglob('*.py'))
        files += list((ROOT/'tests').glob('*.py'))
        files += [p for p in (ROOT/'prototype').iterdir() if p.suffix in {'.md','.html','.js','.css'}]
        for path in files:
            with self.subTest(file=path.name):
                self.assertIsNone(re.search(r'[\u4e00-\u9fff]',path.read_text(encoding='utf-8')),
                                  'Active project source and documentation must use English; original research data are excluded.')

    def test_export_contains_six_scores_no_waveform_or_raw_file(self):
        exported = json.loads(export_json(result()))
        self.assertEqual(len(exported['predictions']),6)
        self.assertNotIn('plot',exported); self.assertNotIn('edf',exported)
        self.assertEqual(exported['prediction_source'],'saved_ridge_loso')

    def test_upload_limits_and_csv_encoding(self):
        edf = SimpleNamespace(size=3,getvalue=lambda:b'EDF')
        with self.assertRaises(ValueError): upload_payload(None,None,'manual',4,14,True)
        with self.assertRaises(ValueError): upload_payload(edf,None,'markers',4,14,True)
        with self.assertRaises(ValueError): upload_payload(SimpleNamespace(size=33*1024**2),None,'manual',4,14,True)
        with self.assertRaises(ValueError): upload_payload(edf,SimpleNamespace(size=300*1024),'markers',4,14,True)
        payload = upload_payload(edf,None,'manual',4,14,True)
        self.assertEqual(payload['edf'],'RURG')
        self.assertTrue(payload['confirmed'])

    def test_launcher_current_interpreter_local_address_and_custom_model(self):
        with patch('tactisense.app.streamlit_launcher.subprocess.call',return_value=0) as call:
            self.assertEqual(serve(Path('model'),8502),0)
        command = call.call_args.args[0]
        self.assertEqual(command[1:4],['-m','streamlit','run'])
        self.assertIn('127.0.0.1',command); self.assertIn('8502',command)
        self.assertEqual(call.call_args.kwargs['env']['EEG_PROTOTYPE_MODEL'],str(Path('model').resolve()))
        for bad in [0,65536,True,8501.5]:
            with self.assertRaises(ValueError): serve(port=bad)


if __name__ == '__main__':
    unittest.main()
