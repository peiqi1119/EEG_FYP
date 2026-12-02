import base64
from http.client import HTTPConnection
import json
from pathlib import Path
import tempfile
from threading import Lock, Thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tactisense.preprocessing.eeg_all_data import sha
from tactisense.features.eeg_features import period_psd,band_features
from tactisense.preprocessing.eeg_pilot import filter_recording
from tactisense.ingestion.questionnaires import DIMENSIONS
from tactisense.app.prototype_app import Prototype,choose_timing,decode_file,extract,inspect_edf,make_server


def timing():
    return dict(reference_start_sample=0,touch_start_sample=512,touch_end_sample=1792,
                reference_start_seconds=0.,touch_start_seconds=4.,touch_end_seconds=14.)


class InputTests(unittest.TestCase):
    def test_unique_markers_and_sample_boundaries(self):
        t,source=choose_timing('markers','type,latency\nTouch,4.001\nStop,14.001\n',None,None,False,20)
        self.assertEqual(t['touch_start_sample'],513)
        self.assertEqual(source,'uploaded_markers')
        self.assertAlmostEqual(t['reference_start_seconds'],.001)

    def test_missing_partial_duplicate_or_bad_markers_never_silently_fallback(self):
        for csv in ['', 'type,latency\ntouch,4\n', 'type,latency\ntouch,4\ntouch,5\nstop,14\n',
                    'type,latency\ntouch,nan\nstop,14\n', 'wrong,columns\n4,14\n']:
            with self.assertRaises(ValueError): choose_timing('markers',csv,4,14,True,20)

    def test_manual_times_require_explicit_confirmation_and_valid_intervals(self):
        with self.assertRaises(ValueError): choose_timing('manual','',4,14,False,20)
        t,source=choose_timing('manual','',4,14,True,20)
        self.assertEqual(t['touch_end_sample'],1792)
        self.assertEqual(source,'user_confirmed_manual')
        for touch,stop in [(True,14),(4,30),(2,14),(4,8),(14,4),(4,float('inf'))]:
            with self.assertRaises(ValueError): choose_timing('manual','',touch,stop,True,20)

    def test_upload_decoding_limits_and_invalid_header(self):
        self.assertEqual(decode_file(base64.b64encode(b'abc').decode()),b'abc')
        for bad in ['', 'not base64!',None,{},'====']:
            with self.assertRaises(ValueError): decode_file(bad)
        with patch('tactisense.app.prototype_app.MAX_FILE',2):
            with self.assertRaises(ValueError): decode_file(base64.b64encode(b'abc').decode())
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'x.edf'; p.write_bytes(b'bad')
            with self.assertRaises(ValueError): inspect_edf(p)

    def test_feature_extraction_reuses_original_math_not_display_points(self):
        times=np.arange(20*128)/128
        raw=np.array([(10+i)*np.sin(2*np.pi*(3+i)*times) for i in range(14)])
        original=raw.copy(); filtered=filter_recording(raw)
        expected=[]
        for a,b in [(0,512),(512,1792)]:
            f,p,_=period_psd(filtered,[[a,b]]); expected.append(band_features(f,p))
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'signal.edf'; path.write_bytes(b'synthetic')
            with patch('tactisense.app.prototype_app.inspect_edf',return_value=dict(duration_seconds=20)),patch('tactisense.app.prototype_app.load_trial',return_value=(raw,[],0)):
                values,plot,summary=extract(path,timing())
        np.testing.assert_allclose(values,expected[1]-expected[0])
        np.testing.assert_array_equal(raw,original)
        self.assertLessEqual(len(plot['times']),850)
        self.assertEqual(len(plot['values']),14)
        self.assertEqual(summary['feature_count'],140)


class ScopeTests(unittest.TestCase):
    def setUp(self):
        self.app=Prototype.__new__(Prototype)
        prediction=Mock(return_value=np.array([[-1.,6.,2.,3.,4.,5.]]))
        self.app.bundle=SimpleNamespace(predict=prediction,training_hashes=set(),model_id='synthetic',
            arrays=dict(minimum=np.zeros(140),maximum=np.ones(140)),manifest=dict(features=[f'f{i}' for i in range(140)]))
        self.app.known={}; self.app.features={}; self.app.replay={}
        self.tmp=tempfile.TemporaryDirectory(); self.path=Path(self.tmp.name)/'x.edf'; self.path.write_bytes(b'synthetic')
        self.features=np.full(140,.25)
        self.mock_extract=patch('tactisense.app.prototype_app.extract',return_value=(self.features,dict(times=[]),dict(max_raw_peak_to_peak_uv=200.,import_warning_count=0)))
        self.mock_extract.start()

    def tearDown(self): self.mock_extract.stop(); self.tmp.cleanup()

    def add_known(self):
        digest=sha(self.path); row=dict(trial_id='synthetic',reference_start_sample='0',touch_start_sample='512',touch_end_sample='1792')
        self.app.known[digest]=[row]; self.app.bundle.training_hashes.add(digest)
        self.app.features['synthetic']={f'f{i}':.25 for i in range(140)}
        self.app.replay['synthetic']={d:dict(actual='1',prediction='2') for d in DIMENSIONS}

    def test_known_exact_record_uses_only_held_out_replay(self):
        self.add_known(); result=self.app.result(self.path,timing(),'test')
        self.assertEqual(result['scope'],'held_out_replay')
        self.assertEqual(result['prediction_source'],'saved_ridge_loso')
        self.app.bundle.predict.assert_not_called()
        self.assertEqual(result['actual']['fear'],1.)

    def test_selected_replay_has_per_target_models_and_post_selection_warning(self):
        from tactisense.ml.prototype_selected_model import MODEL_BY_TARGET, SELECTION_NOTE
        self.add_known()
        self.app.bundle.manifest.update(model_by_target=MODEL_BY_TARGET,post_hoc_selection=True)
        result=self.app.result(self.path,timing(),'test')
        self.assertEqual(result['prediction_source'],'saved_selected_models_loso')
        self.assertEqual(result['target_models'],MODEL_BY_TARGET)
        self.assertTrue(result['post_hoc_selection'])
        self.assertIn(SELECTION_NOTE,result['warnings'])
        self.app.bundle.predict.assert_not_called()

    def test_known_modified_interval_marked_training_demonstration(self):
        self.add_known(); changed=dict(timing(),touch_end_sample=1900,touch_end_seconds=1900/128)
        result=self.app.result(self.path,changed,'user_confirmed_manual')
        self.assertEqual(result['scope'],'training_file_modified_timing')
        self.assertIsNone(result['actual'])
        self.assertEqual(result['predictions']['fear'],-1.)
        self.assertEqual(result['predictions']['stress'],6.)
        self.assertTrue(any('0-5' in s for s in result['warnings']))

    def test_unknown_file_does_not_claim_independent_person_validation(self):
        result=self.app.result(self.path,timing(),'test')
        self.assertEqual(result['scope'],'unmatched_file')
        self.assertFalse(result['training_file_recognised'])
        self.assertTrue(any('new participant' in w for w in result['warnings']))
        self.app.bundle.predict.assert_called_once_with(self.features)

    def test_replay_feature_mismatch_rejected(self):
        self.add_known(); self.app.features['synthetic']['f0']=999
        with self.assertRaises(AssertionError): self.app.result(self.path,timing(),'test')


class HTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=SimpleNamespace(lock=Lock(),status=lambda:dict(ready=True),demo=lambda example:dict(example=example),upload=lambda payload:dict(ok=True))
        cls.server=make_server(cls.app,0)
        cls.thread=Thread(target=cls.server.serve_forever,daemon=True); cls.thread.start()

    @classmethod
    def tearDownClass(cls): cls.server.shutdown(); cls.server.server_close(); cls.thread.join()

    def request(self,path='/',method='GET',body=None,headers=None):
        connection=HTTPConnection('127.0.0.1',self.server.server_port,timeout=5)
        connection.request(method,path,body=body,headers=headers or {})
        result=connection.getresponse(); data=result.read(); code=result.status; content_type=result.getheader('Content-Type')
        connection.close(); return code,data,content_type

    def token(self): return json.loads(self.request('/api/status')[1])['token']

    def test_local_static_and_same_origin_api(self):
        code,data,kind=self.request(); self.assertEqual(code,200); self.assertIn('text/html',kind)
        self.assertIn('TactiSense',data.decode())
        code,data,_=self.request('/api/demo','POST',json.dumps(dict(example='0')),{'Content-Type':'application/json','X-Prototype-Token':self.token()})
        self.assertEqual(code,200); self.assertEqual(json.loads(data)['example'],'0')

    def test_cross_origin_wrong_host_and_missing_token_rejected(self):
        self.assertEqual(self.request('/api/status',headers={'Host':'attacker.invalid'})[0],403)
        self.assertEqual(self.request('/api/status',headers={'Origin':'https://attacker.invalid'})[0],403)
        self.assertEqual(self.request('/api/demo','POST','{}',{'Content-Type':'application/json'})[0],403)

    def test_private_paths_and_unsupported_routes_not_served(self):
        for path in ['/data/raw_eeg/','/../main.py','/%2e%2e/main.py','/model_manifest.json']:
            self.assertEqual(self.request(path)[0],404)

    def test_request_format_and_size_guards(self):
        token=self.token()
        self.assertEqual(self.request('/api/demo','POST','{}',{'X-Prototype-Token':token,'Content-Type':'text/plain'})[0],415)
        self.assertEqual(self.request('/api/demo','POST','[]',{'X-Prototype-Token':token,'Content-Type':'application/json'})[0],400)
        self.assertEqual(self.request('/api/demo','POST','{}',{'X-Prototype-Token':token,'Content-Type':'application/json','Content-Length':'999999999'})[0],413)


if __name__=='__main__': unittest.main()
