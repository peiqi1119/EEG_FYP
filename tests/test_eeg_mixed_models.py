from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tactisense.analysis.eeg_mixed_models import PLAN,adjust_terms,design,diagnostics,fit_model,gls_solution,residuals,run,valid_covariance,wald


def metadata():
    return [dict(participant_id=f'P{p:03d}',object_code=f'O{o:02d}',condition=c,
                 gender='female' if p<=11 else 'male') for p in range(1,23)
            for o in range(1,9) for c in ('blindfolded','eyes_open')]


class MixedModelTests(unittest.TestCase):
    def test_full_rank_sum_coding_and_seven_term_families(self):
        frame,x,names,terms,families=design(metadata())
        self.assertEqual(x.shape,(352,32))
        self.assertEqual(np.linalg.matrix_rank(x),32)
        np.testing.assert_array_equal(x[:,1:].sum(axis=0),np.zeros(31))
        self.assertEqual(len(terms),7)
        self.assertEqual(sum(len(i) for i in terms.values()),31)
        self.assertEqual(sorted(families.values()),sorted(['object']+['condition_and_object_condition']*2+['gender_and_interactions']*4))
        self.assertEqual(len(names),32)
        missing=[r for r in metadata() if not (r['gender']=='female' and r['object_code']=='O01' and r['condition']=='blindfolded')]
        with self.assertRaises(ValueError):
            design(missing)

    def test_joint_wald_and_covariance_guards_are_unit_scale_invariant(self):
        statistic,p=wald(np.array([2.,1.]),np.diag([4.,1.]),[0,1])
        self.assertEqual(statistic,2)
        self.assertAlmostEqual(p,np.exp(-1))
        self.assertTrue(valid_covariance(np.diag([1e-20,1e20])))
        self.assertFalse(valid_covariance([[1,2],[2,1]]))
        self.assertFalse(valid_covariance([[0,0],[0,1]]))
        with self.assertRaises(ValueError):
            wald(np.ones(2),np.array([[1,2],[2,1]]),[0,1])

    def test_synthetic_fit_recovers_known_contrast_and_blup_residuals(self):
        rows=metadata(); frame,x,_,_,_=design(rows)
        groups=frame['participant_id'].to_numpy()
        rng=np.random.default_rng(42)
        effects={p:rng.normal(0,1) for p in sorted(set(groups))}
        beta=np.zeros(32); beta[1]=.7; beta[8]=-.3
        y=x@beta+np.array([effects[p] for p in groups])+rng.normal(0,.25,len(groups))
        fit,attempts=fit_model(y,x,groups)
        self.assertIsNotNone(fit)
        self.assertTrue(attempts[-1]['valid'])
        self.assertAlmostEqual(fit.fe_params[1],.7,delta=.15)
        self.assertAlmostEqual(fit.fe_params[8],-.3,delta=.15)
        fitted,resid=residuals(fit,x,y,groups)
        np.testing.assert_allclose(fitted,fit.fittedvalues,atol=1e-9)
        np.testing.assert_allclose(resid,fit.resid,atol=1e-9)

    def test_fixed_optimizer_fallback_after_numerical_failure(self):
        fake=SimpleNamespace(converged=True,fe_params=np.array([1.,1.]),llf=-2.,scale=1.,
                             cov_re=np.array([[1.]]),cov_params=lambda:np.eye(3))
        with patch('tactisense.analysis.eeg_mixed_models.MixedLM') as model:
            model.return_value.fit.side_effect=[np.linalg.LinAlgError('singular'),fake]
            fit,attempts=fit_model([1.,2.,3.,4.],np.column_stack([np.ones(4),np.arange(4)]),['a','a','b','b'])
        self.assertIs(fit,fake)
        self.assertEqual([r['optimizer'] for r in attempts],['lbfgs','bfgs'])
        self.assertFalse(attempts[0]['valid'])
        self.assertTrue(attempts[1]['valid'])

    def test_gls_guard_rejects_incorrect_converged_boundary_fit(self):
        good=SimpleNamespace(converged=True,fe_params=np.array([1.,1.]),llf=-2.,scale=1.,
                             cov_re=np.array([[1e-32]]),cov_params=lambda:np.eye(3))
        bad=SimpleNamespace(**vars(good)); bad.fe_params=np.array([0.,1.])
        x=np.column_stack([np.ones(4),np.arange(4)])
        with patch('tactisense.analysis.eeg_mixed_models.MixedLM') as model:
            model.return_value.fit.side_effect=[bad,good]
            fit,attempts=fit_model([1.,2.,3.,4.],x,['a','a','b','b'])
        self.assertIs(fit,good)
        self.assertEqual(attempts[0]['reason'],'fixed effects disagree with generalized least-squares equations')
        self.assertTrue(attempts[1]['valid'])

    def test_closed_form_gls_matches_explicit_covariance_inverse(self):
        x=np.column_stack([np.ones(6),np.arange(6)])
        groups=np.repeat(['a','b','c'],2); y=np.array([0.,1.,2.,4.,3.,6.])
        covariance=.5*np.eye(6)+2*(groups[:,None]==groups[None,:])
        information=x.T@np.linalg.solve(covariance,x)
        expected_covariance=np.linalg.inv(information)
        expected=expected_covariance@x.T@np.linalg.solve(covariance,y)
        actual,actual_covariance=gls_solution(y,x,groups,2,.5)
        np.testing.assert_allclose(actual,expected)
        np.testing.assert_allclose(actual_covariance,expected_covariance)

    def test_constant_and_nonfinite_responses_are_not_silently_fitted(self):
        x=np.column_stack([np.ones(4),np.arange(4)])
        fit,attempts=fit_model([2.]*4,x,['a','a','b','b'])
        self.assertIsNone(fit)
        self.assertEqual(attempts[0]['reason'],'constant response')
        with self.assertRaises(ValueError):
            fit_model([np.nan]*4,x,['a','a','b','b'])

    def test_all_planned_family_positions_retained_for_bh_by(self):
        rows=[dict(family=f,p_raw=.001) for f,n in PLAN['families'].items() for _ in range(n)]
        rows[0]['p_raw']=''
        adjust_terms(rows)
        self.assertEqual(len(rows),980)
        self.assertEqual(rows[0]['p_bh'],'')
        self.assertEqual(rows[0]['p_by'],'')
        self.assertEqual(rows[0]['adjustment_input'],1)
        self.assertTrue(all(r['p_by']>=r['p_bh'] for r in rows[1:]))
        with self.assertRaises(ValueError):
            adjust_terms(rows[:-1])

    def test_residual_flags_are_descriptive_not_exclusions(self):
        rows=metadata(); people=np.array([r['participant_id'] for r in rows]); conditions=np.array([r['condition'] for r in rows])
        resid=np.random.default_rng(42).normal(size=352); resid[0]=100
        result=diagnostics(np.zeros(352),resid,people,conditions)
        self.assertTrue(result['diagnostic_flagged'])
        self.assertIn('heavy_tails',result['diagnostic_flags'])
        self.assertIn('extreme_residual',result['diagnostic_flags'])

    def test_nonempty_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); marker=root/'keep.txt'
            marker.write_text('keep',encoding='utf-8')
            with self.assertRaises(ValueError):
                run(root/'missing.json',root/'missing.docx',root)
            self.assertEqual(marker.read_text(encoding='utf-8'),'keep')


if __name__=='__main__':
    unittest.main()
