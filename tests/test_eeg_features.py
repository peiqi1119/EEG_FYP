import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.signal import welch, windows

from tactisense.ingestion.eeg_audit import EEG_CHANNELS, read_csv, write_csv
from tactisense.preprocessing.eeg_all_data import sha
from tactisense.features.eeg_features import FEATURES, band_features, period_psd, run


class FeatureTests(unittest.TestCase):
    def signal(self, amplitude=10, frequency=10, samples=1280):
        return np.tile(amplitude*np.sin(2*np.pi*frequency*np.arange(samples)/128), (14, 1))

    def test_known_sine_power_and_relative_partition(self):
        f, psd, count = period_psd(self.signal(), [[0, 1280]])
        result = band_features(f, psd).reshape(14, 5, 2)
        self.assertEqual(count, 9)
        np.testing.assert_allclose(result[:, 2, 0], 50, atol=1e-10)
        np.testing.assert_allclose(result[:, 2, 1], 1, atol=1e-12)
        np.testing.assert_allclose(result[:, :, 1].sum(axis=1), 1)
        self.assertEqual(len(FEATURES), 140)

    def test_dc_offset_scaling_and_band_mixture(self):
        signal = self.signal() + self.signal(4, 20)
        f, psd, _ = period_psd(signal, [[0, 1280]])
        result = band_features(f, psd)
        _, offset, _ = period_psd(signal+700, [[0, 1280]])
        np.testing.assert_allclose(band_features(f, offset), result, atol=1e-10)
        _, scaled, _ = period_psd(signal*2, [[0, 1280]])
        other = band_features(f, scaled)
        np.testing.assert_allclose(other[::2], result[::2]*4)
        np.testing.assert_allclose(other[1::2], result[1::2])
        np.testing.assert_allclose(result.reshape(14,5,2)[:,3,0], 8, atol=1e-10)

    def test_shared_endpoints_partition_area(self):
        f = np.arange(129)*.5
        result = band_features(f, np.ones((14,129))).reshape(14,5,2)
        np.testing.assert_allclose(result[0,:,0], [3,4,5,17,15])
        np.testing.assert_allclose(result[0,:,1], np.array([3,4,5,17,15])/44)

    def test_gaps_are_not_joined_and_window_counts_weight_psd(self):
        signal = self.signal(samples=2048)
        signal[:,512:1024] = 1e9  # Excluded gap must never enter a Welch window.
        signal[:,1024:] *= 3
        f, psd, count = period_psd(signal, [[0,512],[1024,2048]])
        self.assertEqual(count, 10)  # 3 + 7, not equal interval weighting.
        expected = np.zeros_like(psd)
        for start,end,n in ((0,512,3),(1024,2048,7)):
            _, segment = welch(signal[:,start:end], fs=128, window=windows.hann(256,sym=False),
                nperseg=256, noverlap=128, nfft=256, detrend='constant', scaling='density', average='mean')
            expected += segment*n/10
        np.testing.assert_allclose(psd, expected)
        _, _, count = period_psd(signal, [[0,513]])
        self.assertEqual(count, 3)  # No extra end-aligned or padded window.

    def test_invalid_and_zero_data_fail_without_imputation(self):
        signal = self.signal()
        for intervals in ([], [[0,255]], [[0,512],[500,900]], [[-1,512]], [[0,9000]], [[0.,512]]):
            with self.assertRaises(ValueError):
                period_psd(signal, intervals)
        signal[0,0] = np.nan
        with self.assertRaises(ValueError):
            period_psd(signal, [[0,512]])
        with self.assertRaises(ValueError):
            band_features(np.arange(129)*.5, np.zeros((14,129)))

    def test_pipeline_keeps_flagged_trial_separate_and_checks_provenance(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            signal = root/'signal.npz'
            values = self.signal(samples=1792)
            values[:,512:] *= 2
            np.savez_compressed(signal, filtered_uv=values, channel_names=np.array(EEG_CHANNELS),
                sample_rate_hz=128, reference_start_sample=0, touch_start_sample=512, touch_end_sample=1792,
                raw_source_sha256=np.array('rawhash'))
            row = dict(trial_id='P001_eyes_open_T01_O01', participant_id='P001',condition='eyes_open',
                object_code='O01', included_for_all_data_analysis=True, filtered_file='signal.npz',
                filtered_sha256=sha(signal), source_sha256='rawhash', reference_start_sample=0,
                touch_start_sample=512,touch_end_sample=1792, amplitude_flag_in_any_scenario=True,
                quality_status='not_certified_artifact_free')
            write_csv(root/'manifest.csv', [row], list(row))
            spans = [dict(trial_id=row['trial_id'],artifact_mask_applied=False,sample_rate_hz=128,
                selected_intervals_samples=dict(reference=[[0,512]],touch=[[512,1792]]),
                filtered_sha256=sha(signal),filtered_file='signal.npz')]
            (root/'intervals.json').write_text(json.dumps(spans))
            pointer = dict(active_policy_id='all_collected_trials_v1',quality_flags_exclude_trials=False,
                all_trials_manifest='manifest.csv',all_trials_sha256=sha(root/'manifest.csv'),
                intervals='intervals.json',intervals_sha256=sha(root/'intervals.json'))
            active = root/'active.json'
            active.write_text(json.dumps(pointer))
            with contextlib.redirect_stdout(io.StringIO()):
                run(active,root/'output',expected_trials=1)
            result = read_csv(root/'output/features_private.csv')[0]
            self.assertEqual(len(result),421)
            self.assertNotIn('amplitude_flag_in_any_scenario',result)
            self.assertAlmostEqual(float(result['delta_AF3_alpha_absolute']),150)
            self.assertAlmostEqual(float(result['delta_AF3_alpha_relative']),0)
            meta = read_csv(root/'output/metadata_private.csv')[0]
            self.assertEqual(meta['amplitude_flag_in_any_scenario'],'True')
            with self.assertRaises(ValueError):
                run(active,root/'output',expected_trials=1)
            signal.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                run(active,root/'bad',expected_trials=1)
            self.assertFalse((root/'bad').exists())


if __name__ == '__main__':
    unittest.main()
