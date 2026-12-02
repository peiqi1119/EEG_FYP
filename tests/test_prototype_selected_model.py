"""Numeric SVR/forest export, safe loading and post-selection disclosure."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from tactisense.preprocessing.eeg_all_data import sha
from tactisense.features.eeg_features import CONFIG, FEATURES
from tactisense.ml.eeg_ml import estimator
from tactisense.ingestion.questionnaires import DIMENSIONS
from tactisense.ml.prototype_selected_model import (MODEL_BY_TARGET, SELECTION_NOTE, SelectedBundle,
                                      export_estimator, validate_arrays, predict_numeric,
                                      load_bundle, train, SVR_ONLY_BY_TARGET, SVR_ONLY_NOTE)


def fixture(root, svr_only=False):
    rng = np.random.default_rng(5)
    x = rng.normal(size=(28,140)); probe = rng.normal(size=(9,140))
    expected = []; files = {}; predictors = {}
    families = SVR_ONLY_BY_TARGET if svr_only else MODEL_BY_TARGET
    for dimension,family in families.items():
        y = rng.normal(size=len(x))
        model = (estimator('svr',dict(C=1,epsilon=.1,gamma=.01)) if family == 'svr'
                 else RandomForestRegressor(n_estimators=4,min_samples_leaf=2,random_state=42))
        model.fit(x,y); a = export_estimator(model,family)
        np.savez_compressed(root/(dimension+'.npz'),**a)
        files[dimension+'.npz'] = sha(root/(dimension+'.npz'))
        expected.append(model.predict(probe)); predictors[dimension] = a
    np.savez_compressed(root/'ranges.npz',minimum=x.min(axis=0),maximum=x.max(axis=0))
    (root/'tuning_audit.json').write_text('[]',encoding='utf-8')
    for name in ['ranges.npz','tuning_audit.json']:
        files[name] = sha(root/name)
    m = dict(schema_version=3 if svr_only else 2,
             model_family='svr_only_preview' if svr_only else 'per_target_selected',model_by_target=families,
             targets=list(DIMENSIONS),features=['delta_'+f for f in FEATURES],feature_config=CONFIG,
             files_sha256=files,post_hoc_selection=True,selection_note=SVR_ONLY_NOTE if svr_only else SELECTION_NOTE,
             training_source_sha256=['synthetic'])
    (root/'model_manifest.json').write_text(json.dumps(m),encoding='utf-8')
    return probe,np.asarray(expected).T,m,predictors


class SelectedModelTests(unittest.TestCase):
    def test_svr_only_preview_roundtrip_without_changing_original_policy(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); x, expected, _, _ = fixture(root, svr_only=True)
            bundle = load_bundle(root)
            self.assertEqual(bundle.manifest['schema_version'], 3)
            self.assertEqual(bundle.manifest['model_by_target'], SVR_ONLY_BY_TARGET)
            np.testing.assert_allclose(bundle.predict(x), expected, rtol=1e-10, atol=1e-10)
            self.assertEqual(MODEL_BY_TARGET['liking'], 'random_forest')
            self.assertEqual(MODEL_BY_TARGET['comfort'], 'random_forest')

    def test_svr_preview_requires_its_exact_family_mapping_and_disclosure(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); _, _, manifest, _ = fixture(root, svr_only=True)
            for change in (dict(model_by_target=MODEL_BY_TARGET), dict(selection_note=SELECTION_NOTE),
                           dict(post_hoc_selection=False), dict(model_family='per_target_selected')):
                (root/'model_manifest.json').write_text(json.dumps(dict(manifest, **change)), encoding='utf-8')
                with self.assertRaises(ValueError):
                    load_bundle(root)

    def test_numeric_roundtrip_matches_sklearn_and_target_order(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); x,expected,_,_ = fixture(root)
            bundle = load_bundle(root)
            self.assertIsInstance(bundle,SelectedBundle)
            np.testing.assert_allclose(bundle.predict(x),expected,rtol=1e-10,atol=1e-10)
            np.testing.assert_allclose(bundle.predict(x[0]),expected[:1],rtol=1e-10,atol=1e-10)
            self.assertEqual(bundle.manifest['model_by_target'],MODEL_BY_TARGET)

    def test_invalid_input_and_unclipped_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); fixture(root); bundle = SelectedBundle(root)
            for bad in [np.zeros(139),np.zeros((2,141)),np.full(140,np.inf)]:
                with self.assertRaises(ValueError): bundle.predict(bad)
            for d,family in MODEL_BY_TARGET.items():
                a = bundle.predictors[d]
                if family == 'svr': a['dual'][:] = 0; a['intercept'][:] = 8
                else: a['value'][:] = 8
            np.testing.assert_allclose(bundle.predict(np.zeros(140)),8)

    def test_model_family_order_and_disclosure_cannot_silently_change(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); _,_,m,_ = fixture(root)
            for change in [dict(post_hoc_selection=False),dict(selection_note=''),
                           dict(targets=list(reversed(list(DIMENSIONS)))),
                           dict(model_by_target={d:'svr' for d in DIMENSIONS}),
                           dict(features=list(reversed(m['features'])))]:
                (root/'model_manifest.json').write_text(json.dumps(dict(m,**change)),encoding='utf-8')
                with self.assertRaises(ValueError): SelectedBundle(root)

    def test_checksum_and_missing_files_fail(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); fixture(root)
            with (root/'fear.npz').open('ab') as stream: stream.write(b'corrupt')
            with self.assertRaises(ValueError): SelectedBundle(root)

    def test_forest_float32_boundary_matches_sklearn_comparisons(self):
        boundary = float(np.float32(.1))
        a = dict(offsets=np.array([0,3]),left=np.array([1,-1,-1]),right=np.array([2,-1,-1]),
                 feature=np.array([0,-2,-2]),threshold=np.array([boundary,-2.,-2.]),value=np.array([0.,1.,5.]))
        validate_arrays(a,'random_forest')
        x = np.zeros((2,140)); x[0,0] = boundary+1e-10
        x[1,0] = float(np.nextafter(np.float32(.1),np.float32(1)))
        np.testing.assert_equal(predict_numeric(a,'random_forest',x),[1.,5.])

    def test_forest_cycles_and_cross_tree_nodes_rejected(self):
        a = dict(offsets=np.array([0,3]),left=np.array([1,-1,-1]),right=np.array([2,-1,-1]),
                 feature=np.array([0,-2,-2]),threshold=np.array([.5,-2.,-2.]),value=np.zeros(3))
        for key,change in [('left',np.array([0,-1,-1])),('right',np.array([3,-1,-1])),
                           ('right',np.array([-1,-1,-1])),('feature',np.array([140,-2,-2])),
                           ('offsets',np.array([0,0,3])),('left',np.array([1.,-1.,-1.]))]:
            bad = copy.deepcopy(a); bad[key] = change
            with self.assertRaises(ValueError): validate_arrays(bad,'random_forest')

    def test_invalid_svr_arrays_and_empty_support_constant_model(self):
        a = dict(means=np.zeros(140),scales=np.ones(140),support=np.zeros((0,140)),
                 dual=np.zeros(0),intercept=np.array([2.]),gamma=np.array([.01]))
        validate_arrays(a,'svr')
        np.testing.assert_equal(predict_numeric(a,'svr',np.ones((3,140))),[2.,2.,2.])
        for key,change in [('scales',np.zeros(140)),('gamma',np.array([-1.])),
                           ('intercept',np.array([np.nan])),('support',np.zeros((3,139))),
                           ('means',np.zeros(140,dtype=complex))]:
            with self.assertRaises(ValueError): validate_arrays(dict(a,**{key:change}),'svr')

    def test_nonempty_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); (root/'keep.txt').write_text('keep')
            with self.assertRaises(ValueError): train(root/'missing.json',root)
            self.assertEqual((root/'keep.txt').read_text(),'keep')


if __name__ == '__main__':
    unittest.main()
