"""Post-comparison per-target SVR/forest demo; numeric persistence only."""
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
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
from tactisense.ml.prototype_model import RidgeBundle, LIMITATION

LEGACY_SELECTED_MODEL = ROOT/'data/derived/prototype_selected_model_v2'
DEFAULT_MODEL = ROOT/'data/derived/prototype_ocular_svr_v1'
MODEL_BY_TARGET = dict(fear='svr', stress='svr', relaxation='svr',
                       liking='random_forest', pleasantness='svr', comfort='random_forest')
MODEL_LABELS = {'ridge':'Ridge', 'svr':'SVR', 'random_forest':'Random Forest'}
SVR_ONLY_MODEL = ROOT/'data/derived/prototype_svr_preview_v1'
SVR_ONLY_BY_TARGET = {d:'svr' for d in DIMENSIONS}
SVR_ONLY_NOTE = ('SVR-only preview: six separately fitted SVR models. This family choice was requested '
                 'after reviewing the historical comparison, not independently validated. Performance '
                 'uses the original fixed-family SVR LOSO results; no new evaluation was run.')
SELECTION_NOTE = ('Model families were selected per target after inspecting the existing LOSO comparison. '
                  'The selected configuration has no new independent validation; historical scores are descriptive, not an unbiased evaluation of this selection rule.')
OCULAR_SVR_NOTE = ('SVR was selected for all six ratings by the lowest six-target mean MAE in the ocular-only '
                   'Ridge/SVR/forest comparison. This post-comparison choice has no independent validation. '
                   'Ocular candidate processing is experimental; scores are not confidence probabilities.')


def export_estimator(fitted, family):
    if family == 'svr':
        scaler, model = fitted.steps[0][1], fitted.steps[1][1]
        return dict(means=scaler.mean_, scales=scaler.scale_, support=model.support_vectors_,
                    dual=model.dual_coef_[0], intercept=model.intercept_, gamma=np.array([model._gamma]))
    if family != 'random_forest':
        raise ValueError('Unsupported selected family')
    values = {k:[] for k in ['left','right','feature','threshold','value']}
    offsets = [0]
    for tree in fitted.estimators_:
        t = tree.tree_; offset = offsets[-1]
        values['left'].extend(np.where(t.children_left < 0, -1, t.children_left+offset))
        values['right'].extend(np.where(t.children_right < 0, -1, t.children_right+offset))
        values['feature'].extend(t.feature)
        values['threshold'].extend(t.threshold)
        values['value'].extend(t.value[:,0,0])
        offsets.append(offset+t.node_count)
    result = {key:np.asarray(v,dtype=np.int64 if key in ['left','right','feature'] else float)
              for key,v in values.items()}
    result['offsets'] = np.asarray(offsets,dtype=np.int64)
    return result


def validate_arrays(a, family):
    if any(not np.issubdtype(v.dtype,np.number) or np.issubdtype(v.dtype,np.complexfloating) or not np.isfinite(v).all() for v in a.values()):
        raise ValueError('Model arrays must be finite numeric values')
    if family == 'svr':
        shapes = dict(means=(140,),scales=(140,),intercept=(1,),gamma=(1,))
        if any(a[k].shape != shape for k,shape in shapes.items()):
            raise ValueError('Invalid SVR array shapes')
        if a['support'].ndim != 2 or a['support'].shape[1] != 140 or a['dual'].shape != (len(a['support']),):
            raise ValueError('Invalid SVR support vectors')
        if np.any(a['scales'] <= 0) or a['gamma'][0] <= 0:
            raise ValueError('Invalid SVR scaler or kernel')
        return
    if family != 'random_forest':
        raise ValueError('Unsupported selected family')
    if any(not np.issubdtype(a[k].dtype,np.integer) for k in ['offsets','left','right','feature']):
        raise ValueError('Forest indices must be integers')
    offsets = a['offsets']; n = len(a['value'])
    if offsets.ndim != 1 or len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != n or np.any(np.diff(offsets) <= 0):
        raise ValueError('Invalid forest offsets')
    if any(a[k].shape != (n,) for k in ['left','right','feature','threshold','value']):
        raise ValueError('Invalid forest node shapes')
    for start,end in zip(offsets[:-1],offsets[1:]):
        nodes = np.arange(start,end); left = a['left'][start:end]; right = a['right'][start:end]
        leaf = left == -1
        if np.any((right == -1) != leaf):
            raise ValueError('Forest leaf children disagree')
        branch = ~leaf
        if (np.any(left[branch] <= nodes[branch]) or np.any(right[branch] <= nodes[branch])
                or np.any(left[branch] >= end) or np.any(right[branch] >= end)
                or np.any(a['feature'][start:end][branch] < 0)
                or np.any(a['feature'][start:end][branch] >= 140)):
            raise ValueError('Invalid forest structure; cycles/out-of-tree children rejected')


def predict_numeric(a, family, x):
    if family == 'svr':
        scaled = (x-a['means'])/a['scales']
        kernel = np.exp(-a['gamma'][0]*cdist(scaled,a['support'],'sqeuclidean'))
        return kernel @ a['dual'] + a['intercept'][0]
    # sklearn trees compare float32 inputs against float64 thresholds.
    with np.errstate(over='ignore'):
        values = np.asarray(x,dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError('Forest input exceeds finite float32 range')
    output = np.zeros(len(x))
    for start,end in zip(a['offsets'][:-1],a['offsets'][1:]):
        nodes = np.full(len(x),start,dtype=np.int64)
        for _ in range(end-start):
            active = np.flatnonzero(a['left'][nodes] != -1)
            if not len(active):
                break
            current = nodes[active]
            go_left = values[active,a['feature'][current]] <= a['threshold'][current]
            nodes[active] = np.where(go_left,a['left'][current],a['right'][current])
        else:
            raise ValueError('Forest traversal did not terminate')
        output += a['value'][nodes]
    return output/(len(a['offsets'])-1)


def train(active, output=LEGACY_SELECTED_MODEL, *, svr_only=False):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Selected model directory is not empty; use a fresh output version')
    families = SVR_ONLY_BY_TARGET if svr_only else MODEL_BY_TARGET
    disclosure = SVR_ONLY_NOTE if svr_only else SELECTION_NOTE
    metadata,x,features,source = load_inputs(Path(active))
    upstream = json.loads(source.read_text(encoding='utf-8'))
    targets = source.parent/'targets_private.csv'
    if sha(targets) != upstream['output_sha256']['targets_private.csv']:
        raise ValueError('Targets changed')
    y = align_ratings(metadata,read_csv(targets))
    groups = np.asarray([r['participant_id'] for r in metadata])
    if len(metadata) != 352 or len(np.unique(groups)) != 22:
        raise ValueError('Expected the frozen 352-trial, 22-participant snapshot')
    pointer = json.loads(Path(active).read_text(encoding='utf-8'))
    comparison = ROOT/'data/derived'/pointer['ml_summary']
    if sha(comparison) != pointer['ml_summary_sha256']:
        raise ValueError('Historical comparison changed')
    summary = json.loads(comparison.read_text(encoding='utf-8'))
    for name in ['predictions_private.csv','performance_summary.csv']:
        if sha(comparison.parent/name) != summary['output_sha256'][name]:
            raise ValueError('Historical comparison output changed')
    cv = GroupKFold(n_splits=5,shuffle=True,random_state=42)
    fold = dict(train=np.arange(len(x)),inner=list(cv.split(x,groups=groups)))
    output.mkdir(parents=True,exist_ok=True)
    files = {}; settings = []; fit_audit = []; verified = {}
    with threadpool_limits(limits=1):
        for di,dimension in enumerate(DIMENSIONS):
            family = families[dimension]
            best,scores,logs = tune(family,GRIDS[family],x,y[:,di],groups,fold)
            if best is None or any(r['reason'] for r in logs):
                raise ValueError('Grouped tuning failed; no hidden fallback')
            params = GRIDS[family][best['candidate_index']]
            fitted = estimator(family,params).fit(x,y[:,di])
            arrays = export_estimator(fitted,family); validate_arrays(arrays,family)
            expected = fitted.predict(x)
            actual = predict_numeric(arrays,family,x)
            np.testing.assert_allclose(actual,expected,rtol=1e-9,atol=1e-9)
            # Independent feature points exercise export away from fitting rows.
            probe = np.random.default_rng(42+di).normal(size=(12,140))*x.std(axis=0)+x.mean(axis=0)
            np.testing.assert_allclose(predict_numeric(arrays,family,probe),fitted.predict(probe),rtol=1e-9,atol=1e-9)
            filename = dimension+'.npz'
            np.savez_compressed(output/filename,**arrays); files[filename] = sha(output/filename)
            settings.append(dict(dimension=dimension,model=family,parameters=params,
                                 candidate_scores=scores,inner_participant_mae=best['inner_participant_mae']))
            fit_audit.extend(dict(dimension=dimension,**r) for r in logs)
            verified[dimension] = float(np.max(np.abs(actual-expected)))
            print(f'Prepared {dimension}: {family}; numeric export verified',flush=True)
    np.savez_compressed(output/'ranges.npz',minimum=x.min(axis=0),maximum=x.max(axis=0))
    files['ranges.npz'] = sha(output/'ranges.npz')
    (output/'tuning_audit.json').write_text(json.dumps(fit_audit,indent=2)+'\n',encoding='utf-8')
    files['tuning_audit.json'] = sha(output/'tuning_audit.json')
    manifest = dict(schema_version=3 if svr_only else 2,
                    model_family='svr_only_preview' if svr_only else 'per_target_selected',model_by_target=families,
                    post_hoc_selection=True,selection_note=disclosure,
                    created_utc=datetime.now(timezone.utc).isoformat(),targets=list(DIMENSIONS),
                    features=features,feature_config=CONFIG,training_trials=352,training_participants=22,
                    training_source_sha256=sorted({r['source_sha256'] for r in metadata}),
                    dataset_summary_sha256=sha(source),comparison_summary_sha256=sha(comparison),
                    comparison_output_sha256={n:summary['output_sha256'][n] for n in ['predictions_private.csv','performance_summary.csv']},
                    selection=('User-requested all-SVR preview; original SVR grid retuned within full-data participant groups'
                               if svr_only else 'User-confirmed per-target families from existing outer comparison; original hyperparameter grids retuned only within full-data participant groups'),
                    settings=settings,files_sha256=files,code_sha256=sha(Path(__file__)),
                    numeric_max_abs_error=verified,numpy_version=np.__version__,sklearn_version=sklearn.__version__,
                    limitation=LIMITATION,predictions_clipped=False,artifact_correction=False)
    (output/'model_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    bundle = SelectedBundle(output)
    assert bundle.predict(x).shape == (352,6)
    if sha(targets) != upstream['output_sha256']['targets_private.csv'] or sha(source) != manifest['dataset_summary_sha256']:
        raise ValueError('Training inputs changed')
    print('Verified selected numeric bundle: '+output.name,flush=True)
    return 0


class SelectedBundle:
    def __init__(self, folder):
        folder = Path(folder)
        self.manifest = json.loads((folder/'model_manifest.json').read_text(encoding='utf-8'))
        m = self.manifest
        policies = {2:('per_target_selected',MODEL_BY_TARGET,SELECTION_NOTE),
                    3:('svr_only_preview',SVR_ONLY_BY_TARGET,SVR_ONLY_NOTE),
                    4:('ocular_svr',SVR_ONLY_BY_TARGET,OCULAR_SVR_NOTE)}
        policy = policies.get(m['schema_version'])
        if (policy is None or m['model_family'] != policy[0]
                or m['model_by_target'] != policy[1] or m['targets'] != list(DIMENSIONS)
                or m.get('post_hoc_selection') is not True or m.get('selection_note') != policy[2]):
            raise ValueError('Unsupported selected-model schema or disclosure')
        if m['schema_version'] == 4:
            from tactisense.ml.prototype_ocular_model import validate_manifest
            validate_manifest(m)
        if m['features'] != ['delta_'+f for f in FEATURES] or m['feature_config'] != json.loads(json.dumps(CONFIG)):
            raise ValueError('Selected feature order/settings differ')
        expected = {d+'.npz' for d in DIMENSIONS}|{'ranges.npz','tuning_audit.json'}
        if set(m['files_sha256']) != expected:
            raise ValueError('Incomplete model files')
        for filename in expected:
            if sha(folder/filename) != m['files_sha256'][filename]:
                raise ValueError('Selected model checksum differs')
        self.predictors = {}
        for dimension in DIMENSIONS:
            family = m['model_by_target'][dimension]
            keys = ['means','scales','support','dual','intercept','gamma'] if family == 'svr' else ['offsets','left','right','feature','threshold','value']
            with np.load(folder/(dimension+'.npz'),allow_pickle=False) as z:
                arrays = {k:z[k].copy() for k in keys}
            validate_arrays(arrays,family); self.predictors[dimension] = arrays
        with np.load(folder/'ranges.npz',allow_pickle=False) as z:
            self.arrays = {k:z[k].copy() for k in ['minimum','maximum']}
        if any(v.shape != (140,) or not np.isfinite(v).all() for v in self.arrays.values()) or np.any(self.arrays['minimum'] > self.arrays['maximum']):
            raise ValueError('Invalid selected feature ranges')
        self.training_hashes = set(m['training_source_sha256'])
        self.model_id = sha(folder/'model_manifest.json')[:16]

    def predict(self, values):
        x = np.asarray(values,dtype=float)
        if x.ndim == 1:
            x = x[None,:]
        if x.ndim != 2 or x.shape[1] != 140 or not np.isfinite(x).all():
            raise ValueError('Expected finite 140-column feature matrix')
        result = np.column_stack([predict_numeric(self.predictors[d],self.manifest['model_by_target'][d],x) for d in DIMENSIONS])
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite selected predictions')
        return result


def load_bundle(folder):
    manifest = json.loads((Path(folder)/'model_manifest.json').read_text(encoding='utf-8'))
    return SelectedBundle(folder) if manifest.get('schema_version') in (2,3,4) else RidgeBundle(folder)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Prepare a separate numeric demo bundle; never overwrite an existing model.')
    parser.add_argument('--svr-only', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    raise SystemExit(train(ROOT/'data/derived/ACTIVE_ANALYSIS.json',
                           args.output or (SVR_ONLY_MODEL if args.svr_only else LEGACY_SELECTED_MODEL), svr_only=args.svr_only))
