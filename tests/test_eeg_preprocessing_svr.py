"""Synthetic coverage, identity, leakage and failure tests for matched SVR."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tactisense.features.eeg_features import FEATURES
from tactisense.ml.eeg_ml import evaluate_fold, splits, summarize
from tactisense.ml.eeg_preprocessing_svr import (
    MODELS, align_features, evaluate_branch, paired_rows, run, split_records, verify_original,
)


class PreprocessingSVRTests(unittest.TestCase):
    def rows(self):
        return [dict(trial_id=identifier, **{f'{period}_{f}': value
                     for period, value in (('reference', 1.), ('touch', 3.), ('delta', 2.))
                     for f in FEATURES}) for identifier in ('T1', 'T2')]

    def test_alignment_uses_ids_not_input_order_and_140_deltas_only(self):
        rows = self.rows()
        x = align_features(['T2', 'T1'], list(reversed(rows)))
        np.testing.assert_array_equal(x, np.full((2, 140), 2.))

    def test_missing_duplicate_extra_nonfinite_and_wrong_deltas_rejected(self):
        for change in ('missing', 'duplicate', 'extra', 'nonfinite', 'delta'):
            rows = self.rows()
            if change == 'missing': rows.pop()
            if change == 'duplicate': rows[1] = deepcopy(rows[0])
            if change == 'extra': rows[0]['gender'] = 'female'
            if change == 'nonfinite': rows[0]['delta_'+FEATURES[0]] = np.nan
            if change == 'delta': rows[0]['delta_'+FEATURES[0]] = 9.
            with self.subTest(change=change), self.assertRaises(ValueError):
                align_features(['T1', 'T2'], rows)

    def test_subset_evaluation_excludes_other_models_and_held_out_targets(self):
        rng = np.random.default_rng(10)
        x = rng.normal(size=(16, 4)); y = np.arange(16.) % 6
        groups = np.repeat(['a', 'b', 'c', 'd'], 4); ids = np.array([f'T{i}' for i in range(16)])
        fold = splits(groups)[0]
        with patch('tactisense.ml.eeg_preprocessing_svr.GRIDS', {'svr': [dict(C=1., epsilon=.1, gamma='scale')]}):
            first = evaluate_branch('filter_only', 'fear', y, x, groups, ids, fold)
            changed = y.copy(); changed[fold['test']] += 1000
            second = evaluate_branch('ocular_only', 'fear', changed, x, groups, ids, fold)
        self.assertEqual({r['model'] for r in first['selected']}, set(MODELS))
        self.assertEqual(first['candidate_scores'], second['candidate_scores'])
        self.assertEqual(first['selected'], second['selected'])
        np.testing.assert_array_equal([r['prediction'] for r in first['predictions']],
                                      [r['prediction'] for r in second['predictions']])
        self.assertEqual(len(first['fit_audit']), len(fold['inner'])+3)
        for models, grid in (([], {}), (['svr', 'svr'], {}), (['unknown'], {}), (['svr'], {})):
            with self.assertRaises(ValueError):
                evaluate_fold('fear', y, x, groups, ids, fold, grid, models=models)

    def test_split_export_preserves_held_out_people(self):
        groups = np.repeat(['a', 'b', 'c', 'd'], 4); ids = np.array([f'T{i}' for i in range(16)])
        rows = split_records(splits(groups), ids, groups)
        self.assertEqual(sum(r['stage'] == 'outer_test' for r in rows), 16)
        for row in rows:
            self.assertEqual(row['participant_id'] == row['held_out_participant'], row['stage'] == 'outer_test')

    def test_paired_differences_keep_all_failed_positions(self):
        rows = [dict(branch=branch, dimension='fear', participant_id='P1', model=model,
                     status='predicted', mae=value, rmse=value) for branch, value in
                (('filter_only', 2.), ('car_only', 1.), ('ocular_only', .5)) for model in MODELS]
        comparisons = paired_rows(rows)
        self.assertEqual(len(comparisons), 9)
        self.assertEqual(comparisons[0]['mae_difference'], -1.)
        rows[-3]['status'] = 'failed'; rows[-3]['mae'] = ''; rows[-3]['rmse'] = ''
        comparisons = paired_rows(rows)
        self.assertEqual(len(comparisons), 9)
        self.assertEqual(comparisons[1]['mae_difference'], '')
        summary = summarize([dict(dimension='fear', model='svr', mae='', rmse='', r2='', spearman='')],
                            ['fear'], 1, models=('svr',))
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary[0]['status'], 'incomplete')
        self.assertEqual(summary[0]['mae_mean'], '')

    def test_original_reproduction_checks_every_prediction_and_target(self):
        original = [dict(dimension=str(d), model=m, trial_id=f'T{i}', actual='2', prediction='1')
                    for d in range(6) for m in MODELS for i in range(352)]
        predictions = [dict(branch='filter_only', **r) for r in original]
        self.assertEqual(verify_original(predictions, original), 0.)
        for key, value in (('prediction', '1.01'), ('prediction', ''), ('actual', '3')):
            changed = deepcopy(predictions); changed[0][key] = value
            with self.assertRaises(ValueError):
                verify_original(changed, original)
        with self.assertRaises(ValueError):
            verify_original(predictions[:-1], original)

    def test_nonempty_and_outside_outputs_rejected_without_writes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); output = root/'data/derived/existing'
            output.mkdir(parents=True); keep = output/'keep.txt'
            keep.write_text('keep', encoding='utf-8')
            for target, workers in ((output, 1), (root/'outside', 1), (root/'data/derived/new', 5)):
                with self.assertRaises(ValueError):
                    run(root, root/'data/derived/prep', target, workers)
            self.assertEqual(keep.read_text(encoding='utf-8'), 'keep')


if __name__ == '__main__':
    unittest.main()
