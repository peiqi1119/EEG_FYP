from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tactisense.ml.eeg_ml import (GRIDS, MODELS, array_hash, balanced_mae, estimator, evaluate_fold,
                    metrics, predict_fit, run, splits, summarize, tune)


class MLTests(unittest.TestCase):
    def test_exact_grids_and_cartesian_tie_order(self):
        self.assertEqual([len(v) for v in GRIDS.values()], [6, 36, 8])
        self.assertEqual(GRIDS['svr'][0], dict(C=.1, epsilon=.1, gamma='scale'))
        self.assertEqual(GRIDS['svr'][1], dict(C=.1, epsilon=.1, gamma=.001))
        self.assertEqual(GRIDS['svr'][-1], dict(C=100, epsilon=.5, gamma=.01))
        self.assertEqual(GRIDS['random_forest'][-1], dict(max_depth=None, min_samples_leaf=5, max_features=.5))
        rf = estimator('random_forest', GRIDS['random_forest'][0])
        self.assertEqual(rf.n_estimators, 200)
        self.assertEqual(rf.random_state, 42)
        self.assertTrue(rf.bootstrap)

    def test_nested_splits_exclude_test_person_and_partition_inner_oof(self):
        groups = np.repeat([f'P{i:03d}' for i in range(22)], 16)
        folds = splits(groups)
        self.assertEqual(len(folds), 22)
        self.assertEqual(len(folds[0]['inner']), 5)
        np.testing.assert_array_equal(np.sort(np.concatenate([f['test'] for f in folds])), np.arange(352))
        for f in folds:
            self.assertEqual(len(f['test']), 16)
            seen = []
            for a, b in f['inner']:
                self.assertFalse(set(groups[a]) & set(groups[b]))
                self.assertNotIn(f['participant'], groups[a])
                self.assertNotIn(f['participant'], groups[b])
                seen.extend(b)
            self.assertEqual(sorted(seen), list(f['train']))
        np.testing.assert_array_equal(folds[0]['inner'][0][1], splits(groups)[0]['inner'][0][1])

    def test_reduced_inner_folds_and_insufficient_people(self):
        folds = splits(np.repeat(['a', 'b', 'c'], 2))
        self.assertEqual(len(folds[0]['inner']), 2)
        with self.assertRaises(ValueError):
            splits(np.repeat(['a', 'b'], 10))

    def test_balanced_score_not_trial_weighted(self):
        actual = np.zeros(11); prediction = np.array([10.] + [0.] * 10)
        groups = np.array(['a'] + ['b'] * 10)
        self.assertEqual(balanced_mae(actual, prediction, groups), 5.)
        self.assertNotEqual(balanced_mae(actual, prediction, groups), np.mean(abs(prediction)))

    def test_training_only_scaler_and_constant_feature(self):
        x = np.column_stack([np.arange(6.), np.ones(6)])
        prediction, audit = predict_fit('ridge', dict(alpha=1), x, np.arange(6.), np.array([[1e8, 1.]]))
        self.assertEqual(audit['n_train'], 6)
        self.assertEqual(audit['scaler_mean_sha256'], array_hash(x.mean(axis=0)))
        self.assertEqual(audit['scaler_variance_sha256'], array_hash(x.var(axis=0)))
        self.assertTrue(np.isfinite(prediction).all())
        self.assertGreater(prediction[0], 5)  # deliberately no clipping or rounding

    def test_ties_use_first_listed_candidate_and_failed_fold_invalidates_candidate(self):
        groups = np.repeat(['a', 'b', 'c', 'd'], 2); x = np.arange(8.)[:, None]; y = np.zeros(8)
        fold = splits(groups)[0]
        best, rows, _ = tune('ridge', [dict(alpha=1), dict(alpha=10)], x, y, groups, fold)
        self.assertEqual(best['candidate_index'], 0)
        self.assertEqual(sum(r['selected'] for r in rows), 1)
        def fake(model, params, a, b, c):
            if params['alpha'] == 1: raise ValueError('synthetic failure')
            return np.zeros(len(c)), dict(n_train=len(a), scaler_mean_sha256='', scaler_variance_sha256='', warnings='')
        with patch('tactisense.ml.eeg_ml.predict_fit', side_effect=fake):
            best, rows, logs = tune('ridge', [dict(alpha=1), dict(alpha=10)], x, y, groups, fold)
        self.assertEqual(best['candidate_index'], 1)
        self.assertEqual(rows[0]['inner_participant_mae'], '')
        self.assertTrue(rows[0]['reason'])
        self.assertTrue(any(r['reason'] for r in logs))

    def test_metric_definitions_undefined_counts_and_negative_r2(self):
        out = metrics([1., 1.], [0., 2.])
        self.assertEqual(out['mae'], 1)
        self.assertEqual(out['rmse'], 1)
        self.assertEqual(out['r2'], '')
        self.assertEqual(out['spearman'], '')
        out = metrics([0., 1.], [9., 9.])
        self.assertLess(out['r2'], 0)
        self.assertEqual(out['spearman'], '')
        out = metrics([0., 1.], [1., 0.])
        self.assertAlmostEqual(out['spearman'], -1)
        self.assertEqual(metrics([0., 1.], [.5, .5], eeg_model=False)['r2'], '')

    def test_small_end_to_end_all_models_and_held_out_target_invariance(self):
        rng = np.random.default_rng(42)
        groups = np.repeat(['a', 'b', 'c', 'd'], 4)
        x = rng.normal(size=(16, 3)); y = np.arange(16.) % 6
        ids = np.array([f't{i}' for i in range(16)])
        grid = {m: [v[0]] for m, v in GRIDS.items()}
        results = [evaluate_fold('synthetic', y, x, groups, ids, f, grid) for f in splits(groups)]
        for model in MODELS:
            predicted_ids = [p['trial_id'] for r in results for p in r['predictions'] if p['model'] == model]
            self.assertCountEqual(predicted_ids, ids)
            self.assertTrue(all(r['status'] == 'predicted' for f in results for r in f['selected']))
        f = splits(groups)[0]; changed = y.copy(); changed[f['test']] += 1000
        altered = evaluate_fold('synthetic', changed, x, groups, ids, f, grid)
        self.assertEqual(results[0]['selected'], altered['selected'])
        self.assertEqual(results[0]['candidate_scores'], altered['candidate_scores'])
        np.testing.assert_array_equal([p['prediction'] for p in results[0]['predictions']],
                                      [p['prediction'] for p in altered['predictions']])

    def test_summary_participant_weighting_and_incomplete_coverage(self):
        rows = [dict(dimension='fear', model=m, mae=v, rmse=v, r2='', spearman='')
                for m in MODELS for v in [1., 3.]]
        result = summarize(rows, ['fear'], 2)
        self.assertEqual(result[0]['mae_mean'], 2)
        self.assertAlmostEqual(result[0]['mae_sd'], np.sqrt(2))
        self.assertEqual(result[0]['r2_valid_participants'], 0)
        self.assertEqual(result[0]['r2_median'], '')
        rows[0]['mae'] = ''; rows[0]['rmse'] = ''
        result = summarize(rows, ['fear'], 2)
        self.assertEqual(result[0]['status'], 'incomplete')
        self.assertEqual(result[0]['mae_mean'], '')

    def test_nonempty_output_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); marker = root / 'keep.txt'
            marker.write_text('keep', encoding='utf-8')
            with self.assertRaises(ValueError): run(root/'missing', root/'missing', root)
            self.assertEqual(marker.read_text(encoding='utf-8'), 'keep')


if __name__ == '__main__':
    unittest.main()
