"""Label-blind EDF acquisition/signal inventory; never repairs or excludes data."""

from tactisense.paths import ROOT

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from tactisense.ingestion.eeg_audit import EEG_CHANNELS, read_csv, write_csv
from tactisense.preprocessing.eeg_pilot import filter_recording
from tactisense.preprocessing.eeg_quality import load_trial, longest_constant_run


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def edf_details(path):
    """Read ordinary contiguous EDF, preserving digital samples for rail checks."""
    payload = path.read_bytes()
    if len(payload) < 256:
        raise ValueError('Truncated EDF')
    header_size = int(payload[184:192])
    records = int(payload[236:244])
    seconds = float(payload[244:252])
    channels = int(payload[252:256])
    if channels <= 0 or records <= 0 or seconds <= 0:
        raise ValueError('Invalid EDF structure')
    if header_size != 256 * (channels + 1) or len(payload) < header_size:
        raise ValueError('Invalid EDF header length')
    if payload[192:236].startswith(b'EDF+D'):
        raise ValueError('EDF+D requires explicit discontinuity handling')
    header = payload[256:header_size]

    def fields(offset, width):
        return [header[offset * channels + i * width:offset * channels + (i + 1) * width]
                .decode('ascii').strip() for i in range(channels)]

    labels = fields(0, 16)
    if len(set(labels)) != len(labels):
        raise ValueError('Duplicate signal labels')
    samples = np.array([int(x) for x in fields(216, 8)])
    if (samples <= 0).any() or len(payload) != header_size + 2 * records * int(samples.sum()):
        raise ValueError('Invalid EDF sample counts or payload size')
    digital = np.frombuffer(payload, dtype='<i2', offset=header_size).reshape(records, -1)
    offsets = np.r_[0, np.cumsum(samples)]
    dmin = np.array([float(x) for x in fields(120, 8)])
    dmax = np.array([float(x) for x in fields(128, 8)])
    pmin = np.array([float(x) for x in fields(104, 8)])
    pmax = np.array([float(x) for x in fields(112, 8)])
    if not np.isfinite(np.r_[dmin, dmax, pmin, pmax]).all() or (dmax <= dmin).any() or (pmax <= pmin).any():
        raise ValueError('Invalid EDF calibration')
    values = {label: digital[:, offsets[i]:offsets[i + 1]].reshape(-1)
              for i, label in enumerate(labels)}

    def physical(label):
        i = labels.index(label)
        return (values[label].astype(float) - dmin[i]) * (pmax[i] - pmin[i]) / (dmax[i] - dmin[i]) + pmin[i]

    return dict(labels=labels, samples_per_record=samples, records=records,
                record_seconds=seconds, digital=values, physical=physical,
                digital_min=dmin, digital_max=dmax, transducers=fields(16, 80),
                prefilters=fields(136, 80), units=fields(96, 8))


def array_metrics(data):
    """Numerical rank is not evidence of independent physiological sources."""
    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError('Expected channel-by-sample array with at least two samples')
    finite = np.isfinite(data)
    if not finite.all():
        raise ValueError('Nonfinite EEG samples')
    centered = data - data.mean(axis=1, keepdims=True)
    singular = np.linalg.svd(centered, compute_uv=False)
    tolerance = singular[0] * max(centered.shape) * np.finfo(float).eps
    return dict(samples=data.shape[1], numerical_rank=int((singular > tolerance).sum()),
                smallest_largest_singular_ratio=float(singular[-1] / singular[0]) if singular[0] else 0.0,
                longest_exact_constant_seconds=max(longest_constant_run(v) for v in data) / 128,
                max_peak_to_peak_uv=float(np.ptp(data, axis=1).max()))


def distribution(values):
    values = np.asarray(values, dtype=float)
    return dict(min=float(values.min()), median=float(np.median(values)), max=float(values.max()))


def run(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output is not empty; choose a new output directory')
    derived = root / 'data/derived'
    active_path = derived / 'ACTIVE_ANALYSIS.json'
    active = json.loads(active_path.read_text(encoding='utf-8'))
    prep = derived / 'provisional_preprocessing_v1'
    prep_summary = json.loads((prep / 'processing_summary.json').read_text(encoding='utf-8'))
    manifest = prep / 'processing_manifest_private.csv'
    if sha(manifest) != prep_summary['processing_manifest_sha256']:
        raise ValueError('Processing manifest checksum mismatch')
    all_path = derived / active['all_trials_manifest']
    if sha(all_path) != active['all_trials_sha256']:
        raise ValueError('Active trial checksum mismatch')
    rows = read_csv(manifest)
    active_rows = read_csv(all_path)
    frozen = {r['trial_id']: r for r in active_rows}
    if len(rows) != 352 or len(frozen) != 352 or len({r['trial_id'] for r in rows}) != 352:
        raise ValueError('Expected exactly 352 unique trials')
    counts = Counter(r['participant_id'] for r in rows)
    if len(counts) != 22 or set(counts.values()) != {16} or set(frozen) != {r['trial_id'] for r in rows}:
        raise ValueError('Incomplete participant coverage')
    protected = [active_path, manifest, all_path, derived / active['features'],
                 derived / active['analysis_dataset'], derived / active['ml_summary']]
    for folder in ('prototype_model_v1', 'prototype_selected_model_v2'):
        protected.extend(sorted((derived / folder).glob('*.*')))
    before = {str(p.relative_to(root)): sha(p) for p in protected if p.is_file()}
    results, labels_seen, metadata_seen = [], Counter(), Counter()
    source_checks, sidecar_checks = {}, {}
    for number, row in enumerate(rows, 1):
        identifier = row['trial_id']
        previous = frozen[identifier]
        for key in ('participant_id', 'source_sha256', 'filtered_sha256', 'reference_start_sample',
                    'touch_start_sample', 'touch_end_sample'):
            if previous[key] != row[key]:
                raise ValueError(f'Active/processing mismatch: {identifier}/{key}')
        source = (root / 'data/raw_eeg' / row['source_file']).resolve()
        if source.parent != (root / 'data/raw_eeg').resolve():
            raise ValueError('Unexpected raw source path')
        details = edf_details(source)
        indices = [details['labels'].index(c) for c in EEG_CHANNELS]
        n = int(row['record_samples'])
        if any(details['samples_per_record'][i] / details['record_seconds'] != 128 for i in indices):
            raise ValueError('EEG sampling rate mismatch')
        if any(len(details['digital'][c]) != n for c in EEG_CHANNELS):
            raise ValueError('EEG sample count mismatch')
        raw, warnings, annotations = load_trial(source, row['source_sha256'], stop_sample=n)
        # Independently check digital-to-physical decoding against the existing MNE reader.
        decoded = np.stack([details['physical'](c) for c in EEG_CHANNELS])
        np.testing.assert_allclose(decoded, raw, rtol=1e-10, atol=1e-7)
        if any(details['units'][i] not in ('uV', 'µV') for i in indices):
            raise ValueError('Unsupported EEG units')
        filtered_path = (prep / row['filtered_file']).resolve()
        if not filtered_path.is_relative_to(prep) or sha(filtered_path) != row['filtered_sha256']:
            raise ValueError('Filtered checksum/path mismatch')
        with np.load(filtered_path, allow_pickle=False) as saved:
            filtered = saved['filtered_uv']
            if list(saved['channel_names']) != list(EEG_CHANNELS) or int(saved['sample_rate_hz']) != 128:
                raise ValueError('Filtered channel/rate mismatch')
        fresh = filter_recording(raw)
        np.testing.assert_allclose(fresh, filtered, rtol=0, atol=1e-10)
        a, b, c = (int(row[k]) for k in ('reference_start_sample', 'touch_start_sample', 'touch_end_sample'))
        if not 0 <= a < b < c <= n:
            raise ValueError('Invalid analysis timing')
        result = dict(trial_id=identifier, participant_id=row['participant_id'], condition=row['condition'],
                      timing_source=row['timing_source'], record_samples=n, recording_seconds=n / 128,
                      reference_samples=b - a, touch_samples=c - b, import_warning_count=len(warnings),
                      annotation_count=annotations, filtered_reproduction_max_uv=float(np.max(np.abs(fresh - filtered))))
        for period, bounds in (('full', (0, n)), ('reference', (a, b)), ('touch', (b, c))):
            for state, data in (('raw', raw), ('filtered', filtered)):
                result.update({f'{state}_{period}_{k}': v for k, v in array_metrics(data[:, bounds[0]:bounds[1]]).items()})
            result[f'{period}_digital_rail_samples'] = sum(int(((details['digital'][label][bounds[0]:bounds[1]] == details['digital_min'][i]) |
                                                               (details['digital'][label][bounds[0]:bounds[1]] == details['digital_max'][i])).sum())
                                                         for label, i in zip(EEG_CHANNELS, indices))
            if 'INTERPOLATED' in details['labels'] and len(details['digital']['INTERPOLATED']) == n:
                interpolation = details['physical']('INTERPOLATED')[bounds[0]:bounds[1]]
                # Decode the exported auxiliary field, not its misleading generic EDF unit.
                if not np.isin(interpolation, [0, 1]).all():
                    raise ValueError('Unexpected INTERPOLATED encoding')
                result[f'{period}_vendor_interpolated_samples'] = int((interpolation == 1).sum())
            else:
                result[f'{period}_vendor_interpolated_samples'] = ''
        sidecar = source.with_suffix('.json')
        if sidecar.exists():
            obj = json.loads(sidecar.read_text(encoding='utf-8-sig'))
            # Only acquisition fields: never ratings, demographics or identity fields.
            acquisition = {k: obj.get(k) for k in ('headsetType', 'montageType', 'mappings')}
            sidecar_checks[str(sidecar.relative_to(root))] = sha(sidecar)
        else:
            acquisition = dict(headsetType=None, montageType=None, mappings=None)
        header_info = dict(labels=details['labels'], eeg_transducers=sorted({details['transducers'][i] for i in indices}),
                           eeg_prefilters=sorted({details['prefilters'][i] for i in indices}))
        labels_seen[json.dumps(header_info, sort_keys=True)] += 1
        metadata_seen[json.dumps(acquisition, sort_keys=True)] += 1
        source_checks[str(source.relative_to(root))] = row['source_sha256']
        results.append(result)
        if number % 32 == 0:
            print(f'Inspected {number}/352 recordings; no correction applied', flush=True)
    after = {str(p.relative_to(root)): sha(p) for p in protected if p.is_file()}
    if before != after:
        raise ValueError('Protected input changed during inventory')
    summary = dict(status='inventory_complete_no_artifact_method_qualified', trials=len(results), participants=len(counts),
                   excluded_trials=0, corrected_trials=0, ica_fits=0, questionnaire_targets_loaded=False,
                   recording_seconds=distribution([r['recording_seconds'] for r in results]),
                   reference_seconds=distribution([r['reference_samples'] / 128 for r in results]),
                   touch_seconds=distribution([r['touch_samples'] / 128 for r in results]),
                   timing_sources=dict(Counter(r['timing_source'] for r in results)),
                   header_variants=[dict(count=n, **json.loads(k)) for k, n in labels_seen.items()],
                   acquisition_variants=[dict(count=n, **json.loads(k)) for k, n in metadata_seen.items()],
                   trials_with_import_warnings=sum(r['import_warning_count'] > 0 for r in results),
                   trials_with_annotations=sum(r['annotation_count'] > 0 for r in results),
                   protected_hashes=before, source_sha256=source_checks, sidecar_sha256=sidecar_checks,
                   software=dict(python=platform.python_version(), numpy=np.__version__), code_sha256=sha(Path(__file__)))
    for period in ('full', 'reference', 'touch'):
        summary[period] = dict(
            digital_rail_trials=sum(r[f'{period}_digital_rail_samples'] > 0 for r in results),
            digital_rail_channel_samples=sum(r[f'{period}_digital_rail_samples'] for r in results),
            vendor_interpolation_available_trials=sum(r[f'{period}_vendor_interpolated_samples'] != '' for r in results),
            vendor_interpolation_trials=sum(r[f'{period}_vendor_interpolated_samples'] not in ('', 0) for r in results),
            vendor_interpolated_time_samples=sum(r[f'{period}_vendor_interpolated_samples'] or 0 for r in results))
        for state in ('raw', 'filtered'):
            summary[period][state] = dict(
                rank_counts=dict(Counter(str(r[f'{state}_{period}_numerical_rank']) for r in results)),
                exact_constant_run_ge_one_second_trials=sum(r[f'{state}_{period}_longest_exact_constant_seconds'] >= 1 for r in results),
                peak_to_peak_uv=distribution([r[f'{state}_{period}_max_peak_to_peak_uv'] for r in results]))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'inventory_private.csv', results, list(results[0]))
    summary['inventory_sha256'] = sha(output / 'inventory_private.csv')
    (output / 'inventory_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k not in ('source_sha256', 'sidecar_sha256', 'protected_hashes')}, indent=2))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    run(args.root, args.output or args.root / 'data/derived/preprocessing_feasibility_v1')
