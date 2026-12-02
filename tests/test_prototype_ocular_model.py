"""Uniform SVR loading, processing parity, replay routing and fallback checks."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tactisense.features.eeg_features import CONFIG, FEATURES, period_psd, band_features
from tactisense.ingestion.questionnaires import DIMENSIONS
from tactisense.preprocessing.eeg_all_data import sha
from tactisense.preprocessing.eeg_pilot import filter_recording
from tactisense.ml.eeg_ml import estimator
from tactisense.ml.prototype_selected_model import (
    OCULAR_SVR_NOTE, SVR_ONLY_BY_TARGET, export_estimator, load_bundle,
)
from tactisense.ml.prototype_ocular_model import (
    PROCESSING_ID, preprocessing_spec, process_recording, runtime_signature, train,
)
from tactisense.app.prototype_app import Prototype, extract


def fixture(folder):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(24, 140)); probe = rng.normal(size=(4, 140))
    files, expected = {}, []
    for dimension in DIMENSIONS:
        model = estimator('svr', dict(C=1, epsilon=.1, gamma='scale')).fit(x, rng.normal(size=24))
        np.savez_compressed(folder/(dimension+'.npz'), **export_estimator(model, 'svr'))
        files[dimension+'.npz'] = sha(folder/(dimension+'.npz'))
        expected.append(model.predict(probe))
    np.savez_compressed(folder/'ranges.npz', minimum=x.min(axis=0), maximum=x.max(axis=0))
    (folder/'tuning_audit.json').write_text('[]', encoding='utf-8')
    files.update({name: sha(folder/name) for name in ('ranges.npz', 'tuning_audit.json')})
    manifest = dict(schema_version=4, model_family='ocular_svr', model_by_target=SVR_ONLY_BY_TARGET,
                    targets=list(DIMENSIONS), features=['delta_'+f for f in FEATURES],
                    feature_config=CONFIG, post_hoc_selection=True, selection_note=OCULAR_SVR_NOTE,
                    files_sha256=files, training_source_sha256=['synthetic'],
                    preprocessing_id=PROCESSING_ID, preprocessing_spec=preprocessing_spec(),
                    runtime_signature=runtime_signature(), artifact_free_certification=False,
                    source_files={key: dict(path='data/derived/synthetic/'+key+'.json', sha256='synthetic')
                                  for key in ('feature_source', 'preprocessing_audit_source', 'comparison_summary_source')})
    (folder/'model_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return manifest, probe, np.asarray(expected).T


def fitter(raw, rank, seed, labeler=None, label=2, factor=.8):
    class FakeICA:
        def apply(self, recording, exclude, **kwargs):
            if exclude:
                recording.apply_function(lambda x: x*factor, picks='eeg', channel_wise=False, verbose='ERROR')
            return recording
    scores = np.zeros((rank, 7)); scores[:, 0] = 1
    scores[0, 0] = .05; scores[0, label] = .95
    return dict(ica=FakeICA(), sources=raw.get_data()[:rank].T, scores=scores,
                audit=dict(seed=seed, numerical_checks_passed=True))


class OcularModelTests(unittest.TestCase):
    def test_schema_four_numeric_roundtrip_and_all_svr(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary); _, x, expected = fixture(folder)
            bundle = load_bundle(folder)
            self.assertEqual(bundle.manifest['model_family'], 'ocular_svr')
            self.assertEqual(set(bundle.manifest['model_by_target'].values()), {'svr'})
            np.testing.assert_allclose(bundle.predict(x), expected, rtol=1e-10, atol=1e-10)

    def test_different_processing_software_code_or_disclosure_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary); original, _, _ = fixture(folder)
            for change in ('policy', 'software', 'code', 'certification', 'source', 'disclosure', 'family'):
                manifest = deepcopy(original)
                if change == 'policy': manifest['preprocessing_spec']['removable_labels'] = ['muscle artifact']
                if change == 'software': manifest['runtime_signature']['software']['mne'] = 'different'
                if change == 'code': manifest['runtime_signature']['pipeline_code_sha256'] = {}
                if change == 'certification': manifest['artifact_free_certification'] = True
                if change == 'source': manifest['source_files']['feature_source']['path'] = '../escape'
                if change == 'disclosure': manifest['selection_note'] = ''
                if change == 'family': manifest['model_by_target']['liking'] = 'random_forest'
                (folder/'model_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
                with self.subTest(change=change), self.assertRaises(ValueError):
                    load_bundle(folder)

    def test_shared_processing_matches_candidate_array_and_keeps_muscle(self):
        raw = np.random.default_rng(7).normal(size=(14, 2560)); filtered = filter_recording(raw)
        original = raw.copy(); bounds = [128, 640, 1920]
        for label, factor in ((2, .8), (1, .8), (2, .1)):
            selected_fitter = lambda *a, **k: fitter(*a, **k, label=label, factor=factor)
            delta, processed, audit = process_recording(raw, filtered, bounds, fitter=selected_fitter)
            values = []
            for span in ([[0, 512]], [[512, 1792]]):
                f, density, _ = period_psd(processed, span)
                values.append(band_features(f, density))
            np.testing.assert_array_equal(delta, values[1]-values[0])
            self.assertEqual(audit['interpolated_channels'], [])
            self.assertEqual(bool(audit['applied_components']), label == 2 and factor == .8)
            self.assertFalse(audit['scientific_artifact_validation'])
        np.testing.assert_array_equal(raw, original)

    def test_extract_uses_processed_arrays_and_absolute_plot_origin(self):
        raw = np.random.default_rng(5).normal(size=(14, 2560))
        timing = dict(reference_start_sample=128, touch_start_sample=640, touch_end_sample=1920)
        audit = dict(status='car_only_unresolved', applied_components=[], candidate_components=[0],
                     reason='synthetic guard', bad_channels=[], interpolated_channels=[])
        processed = np.arange(14*1792, dtype=float).reshape(14, 1792)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'test.edf'; path.write_bytes(b'synthetic')
            with patch('tactisense.app.prototype_app.inspect_edf', return_value=dict(duration_seconds=20)), \
                 patch('tactisense.app.prototype_app.load_trial', return_value=(raw, [], 0)), \
                 patch('tactisense.ml.prototype_ocular_model.process_recording', return_value=(np.ones(140), processed, audit)) as process:
                delta, plot, signal = extract(path, timing, preprocessing=PROCESSING_ID)
                self.assertEqual(process.call_args.args[2], [128, 640, 1920])
                np.testing.assert_array_equal(delta, np.ones(140))
                self.assertEqual(plot['times'][0], 1.)
                self.assertEqual(plot['values'][0][0], processed[0, 0])
                self.assertEqual(signal['preprocessing']['status'], 'car_only_unresolved')
                with self.assertRaises(ValueError): extract(path, timing, preprocessing='unknown')

    def test_exact_record_routes_ocular_replay_not_full_data_fit(self):
        app = Prototype.__new__(Prototype)
        columns = ['delta_'+f for f in FEATURES]
        app.bundle = SimpleNamespace(manifest=dict(model_family='ocular_svr', preprocessing_id=PROCESSING_ID,
            model_by_target=SVR_ONLY_BY_TARGET, post_hoc_selection=True, selection_note=OCULAR_SVR_NOTE, features=columns),
            arrays=dict(minimum=np.zeros(140), maximum=np.ones(140)), training_hashes=set(), model_id='synthetic', predict=Mock())
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'x.edf'; path.write_bytes(b'synthetic'); digest = sha(path)
            row = dict(trial_id='T1', reference_start_sample='0', touch_start_sample='512', touch_end_sample='1792')
            app.known = {digest: [row]}; app.bundle.training_hashes.add(digest)
            app.features = {'T1': {k: .5 for k in columns}}
            app.processing_audit = {'T1': dict(status='car_only_no_agreed_artifact')}
            app.replay = {'T1': {d: dict(actual=1., prediction=2.) for d in DIMENSIONS}}
            timing = dict(reference_start_sample=0, touch_start_sample=512, touch_end_sample=1792,
                          reference_start_seconds=0., touch_start_seconds=4., touch_end_seconds=14.)
            processing = dict(processing_id=PROCESSING_ID, status='car_only_no_agreed_artifact', applied_components=[], reason='')
            signal = dict(preprocessing=processing, max_raw_peak_to_peak_uv=10., import_warning_count=0)
            with patch('tactisense.app.prototype_app.extract', return_value=(np.full(140, .5), {}, signal)) as extract_mock:
                value = app.result(path, timing, 'test')
                self.assertEqual(extract_mock.call_args.kwargs, dict(preprocessing=PROCESSING_ID))
                self.assertEqual(value['prediction_source'], 'saved_ocular_svr_loso')
                self.assertEqual(value['model_family'], 'ocular_svr')
                self.assertEqual(value['actual'], {d: 1. for d in DIMENSIONS})
                app.bundle.predict.assert_not_called()
                app.processing_audit['T1']['status'] = 'different'
                with self.assertRaises(ValueError): app.result(path, timing, 'test')

    def test_existing_or_outside_bundle_output_not_changed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); output = root/'data/derived/existing'
            output.mkdir(parents=True); keep = output/'keep.txt'
            keep.write_text('keep', encoding='utf-8')
            for target in (output, root/'outside'):
                with self.assertRaises(ValueError): train(target, root=root)
            self.assertEqual(keep.read_text(encoding='utf-8'), 'keep')


if __name__ == '__main__':
    unittest.main()
