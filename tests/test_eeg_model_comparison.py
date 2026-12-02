"""Family choice must not use test outcomes or discard failed positions."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from tactisense.ml.eeg_model_comparison import (
    FAMILIES, TABLE_KEYS, add_inner_selection, choose_models, combine_results, run, verify_feature_source,
)
from tactisense.preprocessing.eeg_all_data import sha


def result(models, branch=None):
    value = dict(dimension='fear', participant='P1', **{key: [] for key in TABLE_KEYS})
    if branch is not None:
        value['branch'] = branch
    for model in models:
        value['selected'].append(dict(model=model, inner_participant_mae=.5,
                                      status='predicted', parameters='{}'))
        value['predictions'].append(dict(model=model, trial_id='T1', actual=2., prediction=1., reason=''))
        value['participant_metrics'].append(dict(model=model, mae=1., rmse=1., status='predicted'))
    return value


class ModelComparisonTests(unittest.TestCase):
    def test_cached_feature_identity_accepts_native_and_posix_path_spelling(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); folder = root/'data/derived'
            folder.mkdir(parents=True); feature = folder/'feature.csv'
            feature.write_text('same features', encoding='utf-8')
            relative = feature.relative_to(root)
            for spelling in (str(relative), relative.as_posix()):
                verify_feature_source(root, feature, {spelling: sha(feature)})
            for recorded in ({}, {str(relative): 'incorrect'}, {'../escape': sha(feature)}):
                with self.assertRaises(ValueError):
                    verify_feature_source(root, feature, recorded)

    def combined(self):
        return combine_results(result(('ridge', 'random_forest')),
                               result(('svr', 'dummy_mean', 'dummy_median'), 'ocular_only'))

    def test_merge_preserves_all_families_benchmarks_and_sources(self):
        value = self.combined()
        self.assertEqual([r['model'] for r in value['selected']],
                         ['ridge', 'svr', 'random_forest', 'dummy_mean', 'dummy_median'])
        self.assertEqual(len(value['predictions']), 5)

    def test_wrong_cached_branch_person_target_models_or_trials_rejected(self):
        for change in ('branch', 'person', 'dimension', 'model', 'target', 'trial', 'duplicate'):
            fresh = result(('ridge', 'random_forest'))
            cached = result(('svr', 'dummy_mean', 'dummy_median'), 'ocular_only')
            if change == 'branch': cached['branch'] = 'filter_only'
            if change == 'person': cached['participant'] = 'P2'
            if change == 'dimension': cached['dimension'] = 'stress'
            if change == 'model': cached['selected'][0]['model'] = 'ridge'
            if change == 'target': cached['predictions'][0]['actual'] = 3.
            if change == 'trial': cached['predictions'][0]['trial_id'] = 'T2'
            if change == 'duplicate': cached['predictions'].append(deepcopy(cached['predictions'][0]))
            with self.subTest(change=change), self.assertRaises(ValueError):
                combine_results(fresh, cached)

    def test_family_choice_uses_inner_scores_not_outer_error_or_actual(self):
        value = self.combined()
        value['selected'][1]['inner_participant_mae'] = .1
        first = add_inner_selection(deepcopy(value))
        for row in value['predictions']:
            row['actual'] = 5000.; row['prediction'] = -200.
        for row in value['participant_metrics']:
            row['mae'] = 0. if row['model'] == 'random_forest' else 100.
        second = add_inner_selection(value)
        self.assertEqual(first['inner_selected_family'], 'svr')
        self.assertEqual(second['inner_selected_family'], 'svr')
        self.assertEqual(first['selected'][-1]['source_model'], 'svr')

    def test_tie_order_and_failed_outer_winner_no_fallback(self):
        value = self.combined()
        value['selected'][0]['status'] = 'failed'
        value['predictions'][0].update(prediction='', reason='synthetic outer failure')
        value['participant_metrics'][0].update(mae='', rmse='', status='failed')
        selected = add_inner_selection(value)
        self.assertEqual(selected['inner_selected_family'], 'ridge')
        self.assertEqual(selected['selected'][-1]['status'], 'failed')
        self.assertEqual(selected['predictions'][-1]['prediction'], '')
        self.assertEqual(selected['participant_metrics'][-1]['mae'], '')

    def test_no_valid_inner_family_fails_explicitly(self):
        value = self.combined()
        for row in value['selected']: row['inner_participant_mae'] = ''
        with self.assertRaises(ValueError): add_inner_selection(value)

    def test_macro_choice_equal_target_weights_and_per_target_winners(self):
        rows = [dict(dimension=d, model=m, status='complete', mae_mean=v, rmse_mean=v)
                for d, values in (('fear', (1., .9, .8)), ('stress', (1., 1.2, 1.3)))
                for m, v in zip(FAMILIES, values)]
        selected = choose_models(rows, ['fear', 'stress'])
        self.assertEqual(selected['recommended_single_family'], 'ridge')
        self.assertEqual(selected['per_target_families'], dict(fear='random_forest', stress='ridge'))
        self.assertEqual(selected['ranking'][0]['macro_mae'], 1.)
        rows[0].update(status='incomplete', mae_mean='')
        selected = choose_models(rows, ['fear', 'stress'])
        self.assertIsNone(selected['recommended_single_family'])
        self.assertEqual(selected['per_target_families'], {})

    def test_ranking_ties_use_first_family(self):
        rows = [dict(dimension='fear', model=m, status='complete', mae_mean=1., rmse_mean=1.) for m in FAMILIES]
        self.assertEqual(choose_models(rows, ['fear'])['recommended_single_family'], 'ridge')

    def test_nonempty_or_outside_outputs_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); output = root/'data/derived/existing'
            output.mkdir(parents=True); keep = output/'keep.txt'
            keep.write_text('keep', encoding='utf-8')
            for target, workers in ((output, 1), (root/'outside', 1), (root/'data/derived/new', 5)):
                with self.assertRaises(ValueError):
                    run(root, root/'data/derived/source', target, workers)
            self.assertEqual(keep.read_text(encoding='utf-8'), 'keep')


if __name__ == '__main__':
    unittest.main()
