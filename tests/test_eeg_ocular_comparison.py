"""Independent synthetic checks for matched all-trial preprocessing branches."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from tactisense.features.eeg_features import period_psd, band_features
from tactisense.preprocessing.eeg_ocular_comparison import (
    extract_features, verify_baseline, feature_changes, run,
)


class OcularComparisonTests(unittest.TestCase):
    def test_cropped_origin_matches_absolute_full_signal_features(self):
        data = np.random.default_rng(9).normal(size=(14, 2200))
        a, b, c = 101, 613, 1893
        actual = extract_features(data[:, a:c], [a, b, c])
        periods = {}
        for name, spans in (('reference', [[a, b]]), ('touch', [[b, c]])):
            f, density, _ = period_psd(data, spans)
            periods[name] = band_features(f, density)
            np.testing.assert_array_equal([v for k, v in actual.items() if k.startswith(name+'_')], periods[name])
        np.testing.assert_array_equal([v for k, v in actual.items() if k.startswith('delta_')],
                                      periods['touch']-periods['reference'])
        self.assertEqual(len(actual), 420)

    def test_baseline_requires_exact_complete_schema(self):
        verify_baseline({'a': 1.}, {'trial_id': 'T1', 'a': '1.0'})
        for frozen in ({'trial_id': 'T1'}, {'trial_id': 'T1', 'a': '1.0000000001'},
                       {'trial_id': 'T1', 'a': '1', 'extra': '2'}):
            with self.assertRaises(ValueError):
                verify_baseline({'a': 1.}, frozen)

    def test_features_reject_wrong_crop_and_nonfinite_arrays(self):
        for values in (np.ones((14, 1023)), np.full((14, 1024), np.nan)):
            with self.assertRaises(ValueError):
                extract_features(values, [128, 512, 1152])

    def test_changes_keep_fraction_and_power_separate(self):
        rows = {branch: [dict(trial_id='T1', delta_AF3_alpha_absolute=value,
                              delta_AF3_alpha_relative=value/10)] for branch, value in
                (('filter_only', 1.), ('car_only', 2.), ('ocular_only', 2.))}
        changes = feature_changes(rows)
        self.assertEqual(len(changes), 4)
        self.assertEqual(changes[0]['mean_signed_change'], 1.)
        self.assertEqual(changes[0]['units'], 'uV squared')
        self.assertEqual(changes[1]['units'], 'fraction')
        self.assertEqual(changes[2]['max_absolute_change'], 0.)

    def test_nonempty_output_and_escape_rejected_without_mutation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root/'data/derived/keep'
            output.mkdir(parents=True)
            keep = output/'keep.txt'
            keep.write_text('keep', encoding='utf-8')
            for target, workers in ((output, 1), (root/'outside', 1),
                                    (root/'data/derived/new', 5)):
                with self.assertRaises(ValueError):
                    run(root, target, workers)
            self.assertEqual(keep.read_text(encoding='utf-8'), 'keep')


if __name__ == '__main__':
    unittest.main()
