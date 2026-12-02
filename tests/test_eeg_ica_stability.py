import tempfile
import unittest
from pathlib import Path

import numpy as np

from tactisense.preprocessing.eeg_ica_stability import PLAN, distribution, fit_once, inspect_trial, match_components, run


class ICAStabilityTests(unittest.TestCase):
    def test_matching_is_sign_scale_order_and_offset_invariant(self):
        x = np.random.default_rng(1).normal(size=(1000, 3))
        y = x[:, [2, 0, 1]] * [-2, 3, -4] + [10, 20, 30]
        columns, values = match_components(x, y)
        self.assertEqual(columns, [1, 2, 0])
        np.testing.assert_allclose(values, 1, atol=1e-12)

    def test_matching_rejects_invalid_or_constant_arrays(self):
        for right in (np.ones((10, 2)), np.ones((10, 3)), np.full((10, 2), np.nan)):
            with self.assertRaises(ValueError):
                match_components(np.arange(20).reshape(10, 2), right)

    def test_fit_reconstruction_reproducibility_and_input_preservation(self):
        rng = np.random.default_rng(42)
        sources = np.column_stack([rng.laplace(size=2000), rng.uniform(-1, 1, 2000), rng.standard_t(5, 2000)])
        x = sources @ np.array([[1, .2, .4], [.3, 1, .5], [.7, .1, 1]])
        before = x.copy()
        a, left, _ = fit_once(x, 42)
        b, right, _ = fit_once(x, 42)
        self.assertEqual(a['status'], 'converged')
        self.assertLess(a['reconstruction_max_abs_uv'], 1e-10)
        self.assertEqual(a, b)
        np.testing.assert_array_equal(left, right)
        np.testing.assert_array_equal(x, before)

    def test_nonconvergence_is_retained_not_promoted(self):
        parameters = dict(PLAN['parameters'], max_iter=1, tol=1e-15)
        result, _, _ = fit_once(np.random.default_rng(3).normal(size=(200, 4)), 0, parameters)
        self.assertEqual(result['status'], 'nonconverged')
        self.assertIn('ConvergenceWarning', result['warning_categories'])

    def test_bad_fit_input_fails_without_silent_rank_reduction(self):
        for x in (np.ones((100, 3)), np.full((100, 3), np.nan), np.ones((2, 3))):
            with self.assertRaises(ValueError):
                fit_once(x, 0)

    def test_failed_source_still_has_all_seed_and_pair_records(self):
        with tempfile.TemporaryDirectory() as folder:
            row = dict(trial_id='synthetic', participant_id='synthetic', filtered_sha256='wrong')
            fits, pairs, components = inspect_trial((row, str(Path(folder) / 'missing.npz'), str(Path(folder) / 'out.npz')))
            self.assertEqual(len(fits), 3)
            self.assertTrue(all(f['status'] == 'failed' for f in fits))
            self.assertEqual(len(pairs), 3)
            self.assertTrue(all(p['status'] == 'unavailable' for p in pairs))
            self.assertEqual(components, [])
            self.assertFalse((Path(folder) / 'out.npz').exists())

    def test_empty_distribution_and_output_overwrite_guard(self):
        self.assertIsNone(distribution([])['median'])
        self.assertEqual(distribution([1, 2, 3])['median'], 2)
        with tempfile.TemporaryDirectory() as folder:
            sentinel = Path(folder) / 'keep'
            sentinel.write_text('keep', encoding='utf-8')
            with self.assertRaises(ValueError):
                run(folder, folder)
            self.assertEqual(sentinel.read_text(encoding='utf-8'), 'keep')


if __name__ == '__main__':
    unittest.main()
