"""Synthetic descriptive evidence checks; these do not label real artifact truth."""

from pathlib import Path
import json
import tempfile
import unittest

import numpy as np

from tactisense.ingestion.eeg_audit import EEG_CHANNELS
from tactisense.preprocessing.eeg_pilot import filter_recording
from tactisense.preprocessing.eeg_ica_cleaning import fit_infomax, make_raw
from tactisense.preprocessing.eeg_ica_evidence import (
    PLAN, component_metrics, feature_changes, period_features,
    profile_difference, run, trial_evidence, verify_run,
)


class ICAEvidenceTests(unittest.TestCase):
    def test_plan_never_promotes_same_data_evidence_to_artifact_validation(self):
        for key in ('targets_loaded', 'automatic_acceptance', 'scientific_artifact_validation',
                    'refit_ica', 'model_training', 'app_changed'):
            self.assertFalse(PLAN[key])
        self.assertTrue(PLAN['all_components'])
        self.assertTrue(PLAN['all_selected_trials'])
        self.assertEqual(PLAN['excluded_trials'], 0)

    def test_low_frequency_frontal_map_metrics_are_descriptive(self):
        t = np.arange(2048)/128
        pattern = np.zeros(14)
        pattern[0] = 2
        result = component_metrics(pattern, np.sin(2*np.pi*2*t))
        self.assertAlmostEqual(result['frontal_map_energy_fraction'], 1)
        self.assertAlmostEqual(result['posterior_map_energy_fraction'], 0)
        self.assertGreater(result['delta_source_power_fraction'], .999)
        self.assertEqual(result['dominant_frequency_hz'], 2)
        self.assertNotIn('artifact_confirmed', result)

    def test_component_metrics_are_sign_and_scale_invariant(self):
        rng = np.random.default_rng(7)
        pattern, source = rng.normal(size=14), rng.normal(size=2048)
        a, b = component_metrics(pattern, source), component_metrics(-pattern*20, -source*3+100)
        for key in a:
            self.assertAlmostEqual(a[key], b[key], places=10, msg=key)

    def test_high_frequency_posterior_source_is_not_auto_relabelled(self):
        t = np.arange(2048)/128
        pattern = np.zeros(14)
        pattern[list(EEG_CHANNELS).index('O1')] = 1
        result = component_metrics(pattern, np.sin(2*np.pi*35*t))
        self.assertAlmostEqual(result['posterior_map_energy_fraction'], 1)
        self.assertGreater(result['gamma_source_power_fraction'], .999)
        self.assertNotIn('label', result)

    def test_zero_nonfinite_and_mismatched_component_inputs_fail(self):
        for pattern, source in ((np.ones(13), np.ones(512)),
                                (np.zeros(14), np.arange(512)),
                                (np.ones(14), np.ones(512)),
                                (np.ones(14), np.arange(100)),
                                (np.ones(14)*np.nan, np.arange(512))):
            with self.assertRaises(ValueError):
                component_metrics(pattern, source)

    def test_original_welch_feature_shapes_and_partition(self):
        data = filter_recording(np.random.default_rng(3).normal(size=(14, 2048)))
        result = period_features(data, 512)
        self.assertEqual(set(result), {'reference', 'touch'})
        for values in result.values():
            self.assertEqual(values.shape, (14, 5, 2))
            np.testing.assert_allclose(values[:, :, 1].sum(axis=1), 1, atol=1e-12)
        for bad in (300, 1700, 512.):
            with self.assertRaises(ValueError):
                period_features(data, bad)

    def features(self, reference=1, touch=2):
        result = {}
        for name, absolute in (('reference', reference), ('touch', touch)):
            values = np.empty((14, 5, 2))
            values[:, :, 0] = absolute
            values[:, :, 1] = .2
            result[name] = values
        return result

    def test_amplitude_scaling_percent_power_and_native_signed_deltas(self):
        before, after = self.features(1, 2), self.features(4, 8)
        bands, deltas = feature_changes(before, after)
        self.assertEqual(len(bands), 140)
        self.assertEqual(len(deltas), 140)
        self.assertTrue(all(abs(r['absolute_percent_change']-300) < 1e-12 for r in bands))
        self.assertTrue(all(r['relative_percentage_point_change'] == 0 for r in bands))
        absolute = [r for r in deltas if r['units'] == 'uV squared']
        self.assertTrue(all(r['delta_before'] == 1 and r['delta_after'] == 4 and r['delta_change'] == 3 for r in absolute))

    def test_relative_power_change_is_percentage_points_not_relative_percent(self):
        before, after = self.features(), self.features()
        for values in after.values():
            values[:, :, 1] = .175
            values[:, 0, 1] = .3
        bands, _ = feature_changes(before, after)
        self.assertAlmostEqual(bands[0]['relative_percentage_point_change'], 10)

    def test_zero_baseline_stays_undefined_and_negative_delta_is_not_divided(self):
        bands, deltas = feature_changes(self.features(0, 0), self.features(2, 1))
        self.assertTrue(all(r['absolute_percent_change'] is None for r in bands))
        absolute = [r for r in deltas if r['units'] == 'uV squared']
        self.assertTrue(all(r['delta_before'] == 0 and r['delta_after'] == -1 and r['delta_change'] == -1 for r in absolute))
        self.assertTrue(all('percent_change' not in r for r in deltas))

    def test_identical_features_have_no_change(self):
        before = self.features()
        bands, deltas = feature_changes(before, before)
        self.assertTrue(all(r['absolute_change_uv2'] == 0 for r in bands))
        self.assertTrue(all(r['delta_change'] == 0 for r in deltas))

    def test_profile_difference_is_descriptive_normalized_signal_distance(self):
        a = np.arange(140).reshape(14, 10).astype(float)
        self.assertEqual(profile_difference(a, a, a), 0)
        self.assertGreater(profile_difference(a, a*.9, a), 0)
        for bad in (np.ones((13, 10)), np.full((14, 10), np.nan)):
            with self.assertRaises(ValueError):
                profile_difference(a, bad, a)
        with self.assertRaises(ValueError):
            profile_difference(np.ones((14, 10)), a, a)

    def test_old_gate_is_rejected_and_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/'cleaning_summary.json').write_text(json.dumps(dict(scope='pilot')), encoding='utf-8')
            with self.assertRaises(ValueError):
                verify_run(root, root)
            with self.assertRaises(ValueError):
                run(root, root/'outside')
            output = root/'data/derived/test'
            output.mkdir(parents=True)
            (output/'keep.txt').write_text('keep', encoding='utf-8')
            with self.assertRaises(ValueError):
                run(root, output)
            self.assertEqual((output/'keep.txt').read_text(encoding='utf-8'), 'keep')

    def test_replay_retained_sources_and_all_component_coverage(self):
        identifier = 'P001_eyes_open_T01_O01'
        a, b, c = 128, 640, 1920
        data = filter_recording(np.random.default_rng(4).normal(size=(14, 2304)))[:, a:c]
        raw = make_raw(data)
        raw.set_eeg_reference('average', projection=False, verbose='ERROR')
        result = fit_infomax(raw, 3, 42, labeler=lambda inst, ica: np.tile([1, 0, 0, 0, 0, 0, 0], (3, 1)),
                             max_iter=50, w_change=1e99)
        fit = result['ica']
        candidate = fit.apply(raw.copy(), exclude=[0], verbose='ERROR').get_data()*1e6
        audit = dict(trial_id=identifier, status='ica_candidate_experimental', bad_channels=[],
                     interpolated_channels=[], applied_components=[0],
                     reference_start_sample=a, touch_start_sample=b, touch_end_sample=c)
        labels = {(identifier, i): dict(label_seed_42='synthetic unverified', score_seed_42='.9',
                    label_seed_2026='synthetic unverified', score_seed_2026='.9', matched_absolute_correlation='.99')
                  for i in range(3)}
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder/'signals').mkdir()
            (folder/'transforms').mkdir()
            fit.save(folder/'transforms'/f'{identifier}_42-ica.fif', overwrite=False, verbose='ERROR')
            np.savez_compressed(folder/'signals'/f'{identifier}.npz', filtered_uv=data,
                                referenced_uv=raw.get_data()*1e6, candidate_uv=candidate,
                                reference_start_sample=a, touch_start_sample=b, touch_end_sample=c,
                                sample_origin=a, channel_names=np.array(EEG_CHANNELS), sample_rate_hz=128)
            evidence = trial_evidence(folder, audit, labels)
            self.assertEqual(len(evidence['components']), 3)
            self.assertEqual(sum(r['actually_removed'] for r in evidence['components']), 1)
            self.assertEqual(len(evidence['powers']), 280)
            self.assertEqual(len(evidence['deltas']), 280)
            self.assertLess(evidence['retained_source_max_error_in_source_sd'], 1e-8)
            self.assertLess(evidence['excluded_source_max_remaining_sd_ratio'], 1e-8)
            with self.assertRaises(ValueError):
                trial_evidence(folder, dict(audit, interpolated_channels=['AF3']), labels)
            with self.assertRaises(ValueError):
                trial_evidence(folder, audit, {})


if __name__ == '__main__':
    unittest.main()
