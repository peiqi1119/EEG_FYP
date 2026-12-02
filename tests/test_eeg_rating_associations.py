from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.stats import false_discovery_control

from tactisense.analysis.eeg_rating_associations import align_ratings, adjust, design, run
from tactisense.analysis.eeg_mixed_models import fit_model, gls_solution
from tactisense.ingestion.questionnaires import DIMENSIONS


def metadata():
    return [dict(trial_id=f'{p}_{o}_{c}', participant_id=f'P{p:03d}', object_code=f'O{o:02d}',
                 condition=c, gender='female' if p <= 11 else 'male')
            for p in range(1, 23) for o in range(1, 9) for c in ('blindfolded', 'eyes_open')]


class AssociationTests(unittest.TestCase):
    def test_centering_across_all_sixteen_trials_and_additive_design(self):
        rows = metadata(); y = np.random.default_rng(41).integers(0, 6, 352)
        frame, x, names = design(rows, y)
        self.assertEqual(x.shape, (352, 12))
        self.assertFalse(any(':' in n for n in names))
        self.assertIn('rating_mean', names)
        self.assertIn('rating_within', names)
        for _, group in frame.groupby('participant_id'):
            self.assertEqual(len(group), 16)
            self.assertAlmostEqual(group['rating_within'].sum(), 0)
            self.assertTrue(np.all(group['rating_mean'] == group['rating'].mean()))
        np.testing.assert_allclose(frame.rating_within + frame.rating_mean, y)

    def test_constant_person_is_retained_but_fully_constant_rating_is_rank_deficient(self):
        rows = metadata(); y = np.random.default_rng(42).integers(0, 6, 352)
        y[:16] = 3
        frame, x, _ = design(rows, y)
        self.assertEqual(len(x), 352)
        np.testing.assert_array_equal(frame.rating_within.to_numpy()[:16], np.zeros(16))
        with self.assertRaises(ValueError):
            design(rows, np.ones(352))

    def test_trial_id_alignment_not_input_order_and_invalid_values(self):
        rows = metadata()
        targets = [dict(trial_id=r['trial_id'], **{d: i % 6 for d in DIMENSIONS}) for i, r in enumerate(rows)]
        actual = align_ratings(rows, list(reversed(targets)))
        np.testing.assert_array_equal(actual[:, 0], np.arange(352) % 6)
        for bad in (targets[:-1], targets + [targets[0]]):
            with self.assertRaises(ValueError):
                align_ratings(rows, bad)
        for invalid in ('nan', -1, 6, 1.5):
            bad = [dict(r) for r in targets]; bad[0][next(iter(DIMENSIONS))] = invalid
            with self.assertRaises(ValueError):
                align_ratings(rows, bad)

    def test_synthetic_within_person_effect_and_independent_gls(self):
        rows = metadata(); rng = np.random.default_rng(22)
        ratings = rng.integers(0, 6, 352)
        frame, x, names = design(rows, ratings)
        groups = frame.participant_id.to_numpy()
        intercepts = {p: rng.normal(0, 2) for p in sorted(set(groups))}
        beta = np.zeros(12); beta[names.index('rating_within')] = .8
        beta[names.index('rating_mean')] = .5
        y = x @ beta + [intercepts[p] for p in groups] + rng.normal(0, .2, 352)
        fit, _ = fit_model(y, x, groups)
        self.assertIsNotNone(fit)
        self.assertAlmostEqual(fit.fe_params[names.index('rating_within')], .8, delta=.04)
        expected, _ = gls_solution(y, x, groups, float(fit.cov_re[0, 0]), float(fit.scale))
        np.testing.assert_allclose(fit.fe_params, expected, atol=1e-8)

    def test_complete_single_family_and_preserved_na(self):
        rows = [dict(feature=f'f{f}', dimension=d, p_raw=.01) for d in DIMENSIONS for f in range(140)]
        rows[0]['p_raw'] = ''; rows[1]['p_raw'] = .8
        adjust(rows)
        expected = false_discovery_control([1, .8] + [.01] * 838)
        self.assertEqual(rows[0]['p_bh'], '')
        self.assertEqual(rows[0]['adjustment_input'], 1)
        self.assertFalse(rows[0]['bh_significant'])
        np.testing.assert_allclose([r['p_bh'] for r in rows[1:]], expected[1:])
        self.assertTrue(all(r['p_by'] >= r['p_bh'] for r in rows[1:]))
        with self.assertRaises(ValueError):
            adjust(rows[:-1])
        with self.assertRaises(ValueError):
            adjust(rows[:-1] + [rows[0]])

    def test_nonempty_output_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); marker = root / 'keep.txt'
            marker.write_text('keep', encoding='utf-8')
            with self.assertRaises(ValueError):
                run(root / 'missing.json', root / 'missing.docx', root)
            self.assertEqual(marker.read_text(encoding='utf-8'), 'keep')


if __name__ == '__main__':
    unittest.main()
