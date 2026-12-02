import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tactisense.preprocessing.eeg_all_data import sha
from tactisense.features.eeg_features import CONFIG, FEATURES
from tactisense.ml.eeg_ml import estimator
from tactisense.ingestion.questionnaires import DIMENSIONS
from tactisense.ml.prototype_model import RidgeBundle, train


def write_bundle(root,arrays=None,changes=None):
    defaults=dict(coefficients=np.ones((6,140)),intercepts=np.arange(6.),means=np.zeros((6,140)),
                  scales=np.ones((6,140)),minimum=np.zeros(140),maximum=np.ones(140))
    defaults.update(arrays or {})
    np.savez_compressed(root/'ridge_arrays.npz',**defaults)
    manifest=dict(schema_version=1,model_family='ridge',targets=list(DIMENSIONS),features=['delta_'+f for f in FEATURES],
                  feature_config=CONFIG,arrays_sha256=sha(root/'ridge_arrays.npz'),training_source_sha256=['synthetic'])
    manifest.update(changes or {})
    (root/'model_manifest.json').write_text(json.dumps(manifest),encoding='utf-8')


class PrototypeModelTests(unittest.TestCase):
    def test_numeric_export_matches_sklearn_six_targets(self):
        rng=np.random.default_rng(42); x=rng.normal(size=(30,140)); new=rng.normal(size=(7,140))
        arrays=dict(coefficients=[],intercepts=[],means=[],scales=[]); expected=[]
        for _ in DIMENSIONS:
            pipeline=estimator('ridge',dict(alpha=10)).fit(x,rng.normal(size=30))
            scaler,model=pipeline.steps[0][1],pipeline.steps[1][1]
            arrays['coefficients'].append(model.coef_); arrays['intercepts'].append(model.intercept_)
            arrays['means'].append(scaler.mean_); arrays['scales'].append(scaler.scale_)
            expected.append(pipeline.predict(new))
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); write_bundle(root,arrays)
            actual=RidgeBundle(root).predict(new)
            np.testing.assert_allclose(actual,np.array(expected).T,rtol=1e-12,atol=1e-12)

    def test_no_clipping_and_input_guards(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); write_bundle(root)
            bundle=RidgeBundle(root)
            self.assertGreater(bundle.predict(np.ones(140))[0,0],5)
            self.assertLess(bundle.predict(-np.ones(140))[0,0],0)
            for bad in [np.zeros(139),np.zeros((2,141)),np.full(140,np.nan)]:
                with self.assertRaises(ValueError): bundle.predict(bad)

    def test_changed_array_checksum_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); write_bundle(root)
            with (root/'ridge_arrays.npz').open('ab') as f: f.write(b'changed')
            with self.assertRaises(ValueError): RidgeBundle(root)

    def test_feature_order_and_configuration_guarded(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            write_bundle(root,changes=dict(features=list(reversed(['delta_'+f for f in FEATURES]))))
            with self.assertRaises(ValueError): RidgeBundle(root)
            write_bundle(root,changes=dict(feature_config=dict(CONFIG,sample_rate_hz=256)))
            with self.assertRaises(ValueError): RidgeBundle(root)

    def test_invalid_arrays_and_object_deserialization_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for changes in [dict(scales=np.zeros((6,140))),dict(coefficients=np.zeros((5,140))),
                            dict(intercepts=np.full(6,np.inf)),dict(coefficients=np.array([object()],dtype=object))]:
                write_bundle(root,changes)
                with self.assertRaises(ValueError): RidgeBundle(root)

    def test_nonempty_model_directory_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); file=root/'keep.txt'; file.write_text('keep')
            with self.assertRaises(ValueError): train(root/'missing',root)
            self.assertEqual(file.read_text(),'keep')


if __name__=='__main__': unittest.main()
