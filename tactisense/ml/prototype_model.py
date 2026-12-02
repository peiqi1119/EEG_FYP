"""Fit a fixed-family Ridge demonstration bundle; preserve prior LOSO results.

Only numeric arrays + JSON are persisted. Uploaded files are never deserialized
as models. Full-sample training predictions are not an accuracy estimate.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from tactisense.preprocessing.eeg_all_data import sha
from tactisense.ingestion.eeg_audit import read_csv
from tactisense.features.eeg_features import CONFIG, FEATURES
from tactisense.analysis.eeg_mixed_models import load_inputs
from tactisense.ml.eeg_ml import GRIDS, estimator, tune
from tactisense.analysis.eeg_rating_associations import align_ratings
from tactisense.ingestion.questionnaires import DIMENSIONS, ROOT

DEFAULT_MODEL = ROOT / 'data/derived/prototype_model_v1'
LIMITATION = 'Research demonstration with limited predictive value. Filtering does not remove all artifacts; this is not a diagnostic tool or reliable emotion detector.'


def train(active, output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Model folder is not empty; choose a fresh --output, do not overwrite a bundle')
    metadata, x, features, source = load_inputs(Path(active))
    upstream = json.loads(source.read_text(encoding='utf-8'))
    target_path = source.parent / 'targets_private.csv'
    if sha(target_path) != upstream['output_sha256']['targets_private.csv']:
        raise ValueError('Targets changed')
    y = align_ratings(metadata, read_csv(target_path))
    groups = np.array([r['participant_id'] for r in metadata])
    cv = GroupKFold(n_splits=5, shuffle=True, random_state=42)
    inner = list(cv.split(x, groups=groups))
    fold = dict(train=np.arange(len(x)), inner=inner)
    coefficients=[]; intercepts=[]; means=[]; scales=[]; settings=[]
    with threadpool_limits(limits=1):
        for di, dimension in enumerate(DIMENSIONS):
            best, scores, logs = tune('ridge', GRIDS['ridge'], x, y[:,di], groups, fold)
            if best is None or any(r['reason'] for r in logs):
                raise ValueError('Full-sample inner tuning failed; no fallback or hidden candidate removal')
            params=GRIDS['ridge'][best['candidate_index']]
            pipeline=estimator('ridge',params).fit(x,y[:,di])
            scaler, model = pipeline.steps[0][1], pipeline.steps[1][1]
            prediction=(x-scaler.mean_)/scaler.scale_ @ model.coef_ + model.intercept_
            np.testing.assert_allclose(prediction,pipeline.predict(x),rtol=1e-10,atol=1e-10)
            coefficients.append(model.coef_); intercepts.append(model.intercept_)
            means.append(scaler.mean_); scales.append(scaler.scale_)
            settings.append(dict(dimension=dimension,alpha=params['alpha'],candidate_scores=scores,
                                 inner_participant_mae=best['inner_participant_mae']))
            print('Prepared Ridge predictor: '+dimension,flush=True)
    output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output/'ridge_arrays.npz',coefficients=coefficients,intercepts=intercepts,
                        means=means,scales=scales,minimum=x.min(axis=0),maximum=x.max(axis=0))
    manifest=dict(schema_version=1,created_utc=datetime.now(timezone.utc).isoformat(),model_family='ridge',
                  family_choice='Fixed linear baseline for prototype; not selected from outer LOSO outcomes',
                  selection='Five-fold shuffled participant GroupKFold seed42 on all22 people; participant-balanced OOF MAE, first-listed ties',
                  targets=list(DIMENSIONS),features=features,feature_config=CONFIG,
                  training_trials=352,training_participants=22,training_source_sha256=sorted({r['source_sha256'] for r in metadata}),
                  dataset_summary_sha256=sha(source),arrays_sha256=sha(output/'ridge_arrays.npz'),
                  sklearn_version=sklearn.__version__,numpy_version=np.__version__,
                  code_sha256=sha(Path(__file__)),settings=settings,
                  evaluation='No new generalisation estimate; existing fixed-family Ridge LOSO results remain unchanged',
                  predictions_clipped=False,artifact_correction=False,limitation=LIMITATION)
    (output/'model_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    bundle=RidgeBundle(output)
    for di,dimension in enumerate(DIMENSIONS):
        expected=(x-np.asarray(means[di]))/np.asarray(scales[di]) @ np.asarray(coefficients[di])+intercepts[di]
        actual=bundle.predict(x)[:,di]
        np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-10)
    if sha(source)!=manifest['dataset_summary_sha256'] or sha(target_path)!=upstream['output_sha256']['targets_private.csv']:
        raise ValueError('Training source changed')
    print('Verified numeric-only six-target bundle: '+output.name,flush=True)
    return 0


class RidgeBundle:
    def __init__(self,folder):
        folder=Path(folder)
        self.manifest=json.loads((folder/'model_manifest.json').read_text(encoding='utf-8'))
        m=self.manifest
        if m['schema_version']!=1 or m['model_family']!='ridge' or m['targets']!=list(DIMENSIONS):
            raise ValueError('Unsupported model schema')
        if m['features']!=['delta_'+f for f in FEATURES] or m['feature_config']!=json.loads(json.dumps(CONFIG)):
            raise ValueError('Feature order/settings differ from model')
        if sha(folder/'ridge_arrays.npz')!=m['arrays_sha256']:
            raise ValueError('Model array checksum differs')
        with np.load(folder/'ridge_arrays.npz',allow_pickle=False) as z:
            self.arrays={k:z[k].copy() for k in ['coefficients','intercepts','means','scales','minimum','maximum']}
        shapes=dict(coefficients=(6,140),intercepts=(6,),means=(6,140),scales=(6,140),minimum=(140,),maximum=(140,))
        if any(self.arrays[k].shape!=v or not np.isfinite(self.arrays[k]).all() for k,v in shapes.items()):
            raise ValueError('Invalid model dimensions/values')
        if np.any(self.arrays['scales']<=0) or np.any(self.arrays['minimum']>self.arrays['maximum']):
            raise ValueError('Invalid scaler/ranges')
        self.training_hashes=set(m['training_source_sha256'])
        self.model_id=sha(folder/'model_manifest.json')[:16]

    def predict(self,values):
        x=np.asarray(values,dtype=float)
        if x.ndim==1: x=x[None,:]
        if x.ndim!=2 or x.shape[1]!=140 or not np.isfinite(x).all():
            raise ValueError('Expected finite 140-column feature matrix')
        a=self.arrays
        result=np.einsum('ntf,tf->nt',(x[:,None,:]-a['means'])/a['scales'],a['coefficients'])+a['intercepts']
        if not np.isfinite(result).all(): raise ValueError('Nonfinite model predictions')
        return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_MODEL)
    args=parser.parse_args()
    raise SystemExit(train(ROOT/'data/derived/ACTIVE_ANALYSIS.json',args.output))
