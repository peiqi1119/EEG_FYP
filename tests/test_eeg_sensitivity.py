from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.stats import f
from statsmodels.regression.linear_model import OLS

from tactisense.analysis.eeg_sensitivity import block_crv3,comparison,family_comparison,fit_secondary,run,term_f
from tactisense.analysis.eeg_mixed_models import PLAN,adjust_terms,design,fit_model
import test_eeg_mixed_models as mixed_fixtures


class SensitivityTests(unittest.TestCase):
    def synthetic(self):
        rng=np.random.default_rng(17)
        people=np.repeat(np.arange(12),5)
        x=np.column_stack([np.ones(60),rng.normal(size=60)])
        y=x@np.array([.4,.8])+rng.normal(size=12)[people]+rng.normal(size=60)*(.2+people/4)
        return y,x,people

    def test_crv3_matches_direct_delete_cluster_and_library_with_unequal_variance(self):
        y,x,people=self.synthetic()
        robust,covariance,_,_=fit_secondary(y,x,people)
        full=np.linalg.lstsq(x,y,rcond=None)[0]
        deletion=np.stack([np.linalg.lstsq(x[people!=p],y[people!=p],rcond=None)[0] for p in np.unique(people)])
        difference=deletion-full
        expected=11/12*(difference.T@difference)
        np.testing.assert_allclose(robust.params,full,rtol=1e-9,atol=1e-12)
        np.testing.assert_allclose(covariance,expected,rtol=1e-9,atol=1e-12)
        self.assertEqual(robust.df_resid_inference,11)
        self.assertTrue(robust.use_t)

    def test_cluster_labels_not_row_order_determine_blocks(self):
        y,x,people=self.synthetic()
        beta,covariance=block_crv3(y,x,people)
        order=np.random.default_rng(20).permutation(len(y))
        other_beta,other_cov=block_crv3(y[order],x[order],people[order]*10+7)
        np.testing.assert_allclose(other_beta,beta)
        np.testing.assert_allclose(other_cov,covariance)

    def test_term_rank_is_not_reduced_when_full_covariance_is_singular(self):
        covariance=np.diag([1.,0.,2.])
        statistic,p=term_f(np.array([2.,1.,2.]),covariance,[0,2],21)
        self.assertEqual(statistic,3)
        self.assertEqual(p,f.sf(3,2,21))
        with self.assertRaises(ValueError):
            term_f(np.ones(3),covariance,[0,1],21)
        y,x,people=self.synthetic()
        robust,covariance,_,_=fit_secondary(y,x,people)
        statistic,p=term_f(robust.params,covariance,[1],11)
        reference=robust.wald_test([[0,1]],use_f=True,scalar=True)
        self.assertAlmostEqual(statistic,reference.statistic)
        self.assertAlmostEqual(p,reference.pvalue)

    def test_complete_balanced_mean_design_matches_cell_means_and_primary(self):
        metadata=mixed_fixtures.metadata()
        frame,x,names,_,_=design(metadata)
        people=frame['participant_id'].to_numpy()
        rng=np.random.default_rng(42)
        effects={p:rng.normal(size=1)[0] for p in sorted(set(people))}
        beta=np.zeros(32); beta[1]=.5; beta[8]=-.4
        y=x@beta+np.array([effects[p] for p in people])+rng.normal(0,.3,len(people))
        robust,covariance,_,_=fit_secondary(y,x,people)
        original,_=fit_model(y,x,people)
        self.assertIsNotNone(original)
        np.testing.assert_allclose(robust.params,original.fe_params,rtol=1e-7,atol=1e-9)
        predicted=x@robust.params
        for _,group in frame.groupby(['object_code','condition','gender'],observed=True):
            positions=group.index.to_numpy()
            np.testing.assert_allclose(predicted[positions],y[positions].mean())
        self.assertLess(np.linalg.matrix_rank(covariance),32)
        self.assertEqual(robust.df_resid_inference,21)

    def test_comparison_keeps_primary_na_instead_of_calling_it_nonsignificant(self):
        base=dict(feature='synthetic',term='object',family='object',p_raw='',p_bh='',p_by='',
                  bh_significant='False',by_significant='False',model_diagnostic_flags='heavy_tails')
        secondary=dict(feature='synthetic',term='object',family='object',p_raw=.001,p_bh=.01,p_by=.02,
                       bh_significant=True,by_significant=True)
        result=comparison([base],[secondary])[0]
        self.assertEqual(result['comparison_status'],'primary_not_estimable')
        self.assertEqual(result['primary_p_bh'],'')
        self.assertTrue(result['sensitivity_bh_significant'])
        with self.assertRaises(ValueError):
            comparison([base],[secondary,secondary])

    def test_full_family_counts_include_failures_and_disagreements(self):
        primary=[]; secondary=[]
        for family,size in PLAN['families'].items():
            for i in range(size):
                primary.append(dict(feature=f'{family}_{i}',term='synthetic',family=family,p_raw=.001,p_bh=.001,p_by=.002,
                                    bh_significant='True',by_significant='True',model_diagnostic_flags=''))
                secondary.append(dict(feature=f'{family}_{i}',term='synthetic',family=family,p_raw=.8))
        primary[0].update(p_raw='',p_bh='',p_by='',bh_significant='False',by_significant='False')
        secondary[1]['p_raw']=''
        adjust_terms(secondary)
        counts=family_comparison(comparison(primary,secondary))
        self.assertEqual(counts['object']['planned'],140)
        self.assertEqual(counts['object']['primary_na'],1)
        self.assertEqual(counts['object']['sensitivity_na'],1)
        self.assertEqual(counts['object']['not_retained_bh'],138)
        self.assertEqual(counts['object']['primary_significant_sensitivity_na_bh'],1)

    def test_degenerate_data_and_nonempty_output_fail_without_overwrite(self):
        y,x,people=self.synthetic()
        with self.assertRaises(ValueError):
            fit_secondary(np.ones(len(y)),x,people)
        with self.assertRaises(ValueError):
            block_crv3(y,x,np.zeros(len(y)))
        with self.assertRaises(ValueError):
            block_crv3(y,np.ones((len(y),2)),people)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); marker=root/'keep.txt'
            marker.write_text('keep',encoding='utf-8')
            with self.assertRaises(ValueError):
                run(root/'absent.json',root)
            self.assertEqual(marker.read_text(encoding='utf-8'),'keep')


if __name__=='__main__':
    unittest.main()
