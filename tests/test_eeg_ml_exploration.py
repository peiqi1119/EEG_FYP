"""Exploratory feature/pipeline checks on synthetic data only."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from tactisense.features.eeg_features import FEATURES
from tactisense.ml.eeg_ml import array_hash, splits
from tactisense.ml.eeg_ml_exploration import (GRIDS, VARIANTS, CONFIGS, PLAN, build_variants,
                                estimator, predict_fit, evaluate_fold, summarize, run)


def source_rows(n=4):
    rows=[]; original=[]
    for i in range(n):
        row=dict(trial_id=f'T{i}'); delta=[]
        for j,f in enumerate(FEATURES):
            reference=1.+i+j/100 if f.endswith('_absolute') else .05+i/1000
            touch=reference*2 if f.endswith('_absolute') else reference+.01
            row['reference_'+f]=reference; row['touch_'+f]=touch
            row['delta_'+f]=touch-reference; delta.append(touch-reference)
        rows.append(row); original.append(delta)
    return rows,np.array(original)


class ExplorationTests(unittest.TestCase):
    def test_fixed_grids_order_and_no_promotion_policy(self):
        self.assertEqual([p['n_components'] for p in GRIDS['pls']],[1,2,5])
        self.assertEqual(len(GRIDS['elastic_net']),9)
        self.assertEqual(GRIDS['elastic_net'][0],dict(alpha=.01,l1_ratio=.1))
        self.assertEqual(CONFIGS[0],'pls__original_delta')
        self.assertEqual(len(CONFIGS),6)
        self.assertEqual(PLAN['exclusions'],0)

    def test_feature_joins_formulas_and_shape(self):
        rows,x=source_rows(); ids=[r['trial_id'] for r in rows]
        variants=build_variants(ids,list(reversed(rows)),x)
        self.assertEqual({k:v.shape[1] for k,v in variants.items()},dict(original_delta=140,relative_delta=70,log_absolute_change=70))
        np.testing.assert_array_equal(variants['original_delta'],x)
        np.testing.assert_allclose(variants['relative_delta'],.01)
        np.testing.assert_allclose(variants['log_absolute_change'],np.log10(2))
        variants['original_delta'][0,0]=999
        self.assertNotEqual(x[0,0],999)

    def test_bad_feature_identity_nonpositive_power_and_changed_delta_fail(self):
        rows,x=source_rows(); ids=[r['trial_id'] for r in rows]
        with self.assertRaises(ValueError): build_variants(ids,rows+[rows[0]],x)
        with self.assertRaises(ValueError): build_variants(ids,rows[:-1],x)
        bad=copy.deepcopy(rows); bad[0]['reference_'+FEATURES[0]]=0
        with self.assertRaises((ValueError,AssertionError)): build_variants(ids,bad,x)
        bad=copy.deepcopy(rows); bad[0]['delta_'+FEATURES[0]]=float('nan')
        with self.assertRaises(ValueError): build_variants(ids,bad,x)
        with self.assertRaises(AssertionError): build_variants(ids,rows,x+1)
        zero=copy.deepcopy(rows); zx=x.copy()
        for period in ['reference','touch','delta']: zero[0][period+'_'+FEATURES[0]]=0.
        zx[0,0]=0.
        with self.assertRaisesRegex(ValueError,'strictly positive'): build_variants(ids,zero,zx)

    def test_scaler_is_training_only_for_both_models(self):
        rng=np.random.default_rng(2); x=rng.normal(size=(20,8)); y=x[:,0]+rng.normal(size=20)*.1
        for family,params in [('pls',dict(n_components=2)),('elastic_net',dict(alpha=.1,l1_ratio=.5))]:
            p,audit=predict_fit(family,params,x,y,np.full((2,8),1000.))
            self.assertTrue(np.isfinite(p).all())
            self.assertEqual(audit['scaler_mean_sha256'],array_hash(x.mean(axis=0)))
            fitted=estimator(family,params).fit(x,y)
            np.testing.assert_allclose(p,fitted.predict(np.full((2,8),1000.)).reshape(-1))

    def test_convergence_warning_invalidates_fit(self):
        import warnings
        fake=unittest.mock.Mock()
        def fit(*_): warnings.warn('synthetic convergence',ConvergenceWarning)
        fake.fit.side_effect=fit; fake.predict.return_value=np.ones(2)
        with patch('tactisense.ml.eeg_ml_exploration.estimator',return_value=fake):
            with self.assertRaisesRegex(ValueError,'Convergence'): predict_fit('pls',{},np.ones((3,2)),np.ones(3),np.ones((2,2)))

    def inputs(self):
        rng=np.random.default_rng(42); x=rng.normal(size=(24,8)); y=x[:,0]*.3+2
        return {v:x*(i+1) for i,v in enumerate(VARIANTS)},y,np.repeat(['a','b','c','d'],6),np.array([f't{i}' for i in range(24)])

    def test_held_out_target_perturbation_cannot_change_selection_or_predictions(self):
        variants,y,groups,ids=self.inputs(); fold=splits(groups)[0]
        grids=dict(pls=[dict(n_components=1)],elastic_net=[dict(alpha=.1,l1_ratio=.5)])
        first=evaluate_fold('test',y,variants,groups,ids,fold,grids)
        changed=y.copy(); changed[fold['test']]+=1000
        second=evaluate_fold('test',changed,variants,groups,ids,fold,grids)
        self.assertEqual(first['selected'],second['selected'])
        self.assertEqual([r['prediction'] for r in first['predictions']],[r['prediction'] for r in second['predictions']])
        self.assertNotEqual(first['predictions'][0]['actual'],second['predictions'][0]['actual'])
        chosen=next(r for r in first['selected'] if r['model']=='inner_selected')
        best=min([r for r in first['selected'] if '__' in r['model']],key=lambda r:r['inner_participant_mae'])
        self.assertEqual(chosen['configuration'],best['model'])

    def test_all_failed_candidates_and_no_outer_fallback(self):
        variants,y,groups,ids=self.inputs(); fold=splits(groups)[0]
        with patch('tactisense.ml.eeg_ml_exploration.predict_fit',side_effect=ValueError('synthetic failure')):
            r=evaluate_fold('test',y,variants,groups,ids,fold,dict(pls=[dict(n_components=1)]))
        selected=next(s for s in r['selected'] if s['model']=='inner_selected')
        self.assertTrue(selected['reason'])
        self.assertTrue(all(p['prediction']=='' for p in r['predictions'] if not p['model'].startswith('dummy_')))
        self.assertTrue(all(p['prediction']!='' for p in r['predictions'] if p['model'].startswith('dummy_')))

    def test_first_listed_ties_and_group_balanced_error(self):
        variants,y,groups,ids=self.inputs(); fold=splits(groups)[0]
        with patch('tactisense.ml.eeg_ml_exploration.predict_fit',return_value=(np.full(6,2.),{})):
            # Inner folds contain six or twelve rows, so use the actual requested length.
            with patch('tactisense.ml.eeg_ml_exploration.predict_fit',side_effect=lambda m,p,a,b,c:(np.full(len(c),2.),{})):
                r=evaluate_fold('test',y,variants,groups,ids,fold,dict(pls=[dict(n_components=1),dict(n_components=2)]))
        s=next(s for s in r['selected'] if s['model']=='inner_selected')
        self.assertEqual(s['configuration'],'pls__original_delta'); self.assertEqual(s['candidate_index'],0)

    def test_selected_outer_failure_does_not_fallback_to_successful_pipeline(self):
        variants,y,groups,ids=self.inputs(); fold=splits(groups)[0]
        def fake(family,params,xtrain,ytrain,xtest):
            if len(xtrain)==len(fold['train']) and np.allclose(xtrain,variants['original_delta'][fold['train']]):
                raise ValueError('Outer failure for the inner winner')
            return np.full(len(xtest),2.),{}
        with patch('tactisense.ml.eeg_ml_exploration.predict_fit',side_effect=fake):
            r=evaluate_fold('test',y,variants,groups,ids,fold,dict(pls=[dict(n_components=1)]))
        chosen=next(s for s in r['selected'] if s['model']=='inner_selected')
        self.assertEqual(chosen['configuration'],'pls__original_delta')
        self.assertTrue(chosen['reason'])
        self.assertTrue(all(p['prediction']=='' for p in r['predictions'] if p['model']=='inner_selected'))
        self.assertTrue(all(p['prediction']!='' for p in r['predictions'] if p['model']=='pls__relative_delta'))

    def test_incomplete_coverage_never_gets_partial_mean(self):
        rows=[dict(dimension='test',model='pls',participant_id='a',mae=1.,rmse=1.,r2='',spearman='')]
        out=summarize(rows,['test'],['pls'],2)[0]
        self.assertEqual(out['status'],'incomplete'); self.assertEqual(out['mae_mean'],'')
        with self.assertRaises(ValueError): summarize(rows+rows,['test'],['pls'],2)

    def test_nonempty_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory); (output/'keep.txt').write_text('keep')
            with self.assertRaises(ValueError): run(output/'missing.json',output)
            self.assertEqual((output/'keep.txt').read_text(),'keep')


if __name__=='__main__': unittest.main()
