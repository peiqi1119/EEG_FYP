"""Local-only offline EDF prediction prototype. Not an internet production service."""
import argparse
import base64
import binascii
import csv
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import secrets
import tempfile
from threading import Lock
from urllib.parse import urlsplit

import numpy as np

from tactisense.preprocessing.eeg_all_data import sha
from tactisense.ingestion.eeg_audit import EEG_CHANNELS, read_csv, read_edf_header
from tactisense.features.eeg_features import band_features, period_psd
from tactisense.preprocessing.eeg_pilot import filter_recording
from tactisense.preprocessing.eeg_quality import load_trial
from tactisense.ingestion.eeg_timing import marker_intervals
from tactisense.ingestion.questionnaires import DIMENSIONS, ROOT
from tactisense.ml.prototype_model import DEFAULT_MODEL as RIDGE_MODEL, LIMITATION
from tactisense.ml.prototype_selected_model import DEFAULT_MODEL, load_bundle, SELECTION_NOTE

MAX_FILE = 32 * 1024 * 1024
MAX_BODY = 46 * 1024 * 1024
MAX_SECONDS = 600
STATIC = ROOT/'prototype'

# Lowest six-rating MAE in the frozen participant-held-out ocular SVR results.
# Keep these trial IDs in display order and bundle their corresponding EDFs.
OCULAR_DEMO_TRIAL_IDS = (
    'P022_eyes_open_T01_O04',
    'P022_eyes_open_T06_O03',
    'P016_blindfolded_T04_O05',
)


def decode_file(value):
    if not isinstance(value,str) or len(value)>((MAX_FILE+2)//3)*4:
        raise ValueError('EDF files must not exceed 32 MB.')
    try: content=base64.b64decode(value,validate=True)
    except (ValueError,binascii.Error): raise ValueError('Invalid file encoding.') from None
    if not content or len(content)>MAX_FILE: raise ValueError('The file is empty or exceeds 32 MB.')
    return content


def inspect_edf(path):
    # Bound header allocations before calling the existing EDF inspector.
    with path.open('rb') as f: fixed=f.read(256)
    try:
        count=int(fixed[252:256]); records=int(fixed[236:244]); seconds=float(fixed[244:252])
        if len(fixed)!=256 or not 1<=count<=128 or records<1 or not math.isfinite(seconds) or not 0<seconds*records<=MAX_SECONDS:
            raise ValueError()
        if fixed[192:236].startswith(b'EDF+D'): raise ValueError()
        header=read_edf_header(path)
        if not header['eeg_header_valid'] or not header['payload_size_valid']: raise ValueError()
    except (ValueError,IndexError,UnicodeError,OverflowError):
        raise ValueError('A complete, continuous 128 Hz EDF with the 14 study EEG channels (microvolts) is required; maximum duration is 10 minutes.') from None
    return header


def choose_timing(mode, marker_text, touch, stop, confirmed, duration):
    if mode=='markers':
        if not isinstance(marker_text,str) or not marker_text or len(marker_text.encode('utf-8'))>256*1024:
            raise ValueError('Provide an event CSV or explicitly confirm manual timing.')
        reader=csv.DictReader(io.StringIO(marker_text.lstrip('\ufeff')))
        if not reader.fieldnames or not {'type','latency'}<=set(reader.fieldnames):
            raise ValueError('The event CSV must contain type and latency columns, with times in seconds.')
        events=list(reader)
        if len(events)>1000: raise ValueError('Too many events.')
        touches=[e for e in events if str(e.get('type','')).strip().casefold()=='touch']
        stops=[e for e in events if str(e.get('type','')).strip().casefold()=='stop']
        if len(touches)!=1 or len(stops)!=1:
            raise ValueError('Exactly one touch and one stop event are required. Missing or duplicate markers are not guessed; verify them or confirm manual timing.')
        try: timing=marker_intervals([dict(type='touch',latency=touches[0]['latency']),dict(type='stop',latency=stops[0]['latency'])],duration)
        except (ValueError,KeyError,TypeError,OverflowError): raise ValueError('Invalid marker timing: reference must be at least 3 seconds and touch at least 6 seconds, within the recording.') from None
        return timing,'uploaded_markers'
    if mode!='manual' or confirmed is not True:
        raise ValueError('Confirm manual timing before continuing. The 4-14 second rule is not applied automatically.')
    if isinstance(touch,bool) or isinstance(stop,bool): raise ValueError('Touch times must be numbers in seconds.')
    try: timing=marker_intervals([dict(type='touch',latency=float(touch)),dict(type='stop',latency=float(stop))],duration)
    except (ValueError,KeyError,TypeError,OverflowError): raise ValueError('Invalid manual timing: reference must be at least 3 seconds and touch at least 6 seconds, within the recording.') from None
    return timing,'user_confirmed_manual'


def extract(path,timing, *, preprocessing='filter_only'):
    header=inspect_edf(path)
    n=round(header['duration_seconds']*128)
    if timing['touch_end_sample']>n: raise ValueError('Touch end exceeds the recording duration.')
    try: raw, warnings, _=load_trial(path,sha(path),n)
    except (OSError,ValueError,RuntimeError): raise ValueError('Unable to read EEG data from this EDF.') from None
    filtered=filter_recording(raw)
    a,b,c=(timing[k] for k in ['reference_start_sample','touch_start_sample','touch_end_sample'])
    processing = dict(processing_id='filter_only', status='filter_only', applied_components=[],
                      scientific_artifact_validation=False, reason='')
    if preprocessing == 'ocular_only_rank_v1':
        from tactisense.ml.prototype_ocular_model import process_recording
        delta, processed, audit = process_recording(raw,filtered,[a,b,c])
        processing = dict(processing_id=preprocessing, status=audit['status'],
                          applied_components=audit['applied_components'],
                          candidate_components=audit['candidate_components'], reason=audit['reason'],
                          bad_channels=audit['bad_channels'], interpolated_channels=audit['interpolated_channels'],
                          scientific_artifact_validation=False, automatic_trial_exclusion=False)
    elif preprocessing == 'filter_only':
        values=[]
        for start,end in [(a,b),(b,c)]:
            freq,power,_=period_psd(filtered,[[start,end]])
            values.append(band_features(freq,power))
        delta=values[1]-values[0]
        processed=filtered[:,a:c]
    else:
        raise ValueError('Unsupported model preprocessing; no silent filter-only fallback')
    peak=float(np.max(np.ptp(raw[:,a:c],axis=1)))
    indices=np.unique(np.linspace(a,c-1,min(c-a,850)).astype(int))
    plot=dict(times=np.round(indices/128,5).tolist(),channels=list(EEG_CHANNELS),
              values=np.round(processed[:,indices-a],4).tolist(),display_only_downsampled=True)
    return delta,plot,dict(duration_seconds=header['duration_seconds'],sample_rate_hz=128,
                          channels=14,feature_count=140,max_raw_peak_to_peak_uv=peak,
                          import_warning_count=len(warnings),preprocessing=processing)


class Prototype:
    def __init__(self,model_folder=DEFAULT_MODEL):
        self.bundle=load_bundle(model_folder); self.lock=Lock()
        pointer=json.loads((ROOT/'data/derived/ACTIVE_ANALYSIS.json').read_text(encoding='utf-8'))
        source=ROOT/'data/derived'/pointer['analysis_dataset']
        if sha(source)!=self.bundle.manifest['dataset_summary_sha256']:
            raise ValueError('Model and active dataset differ')
        summary=json.loads(source.read_text(encoding='utf-8'))
        for name in ['analysis_metadata_private.csv','predictors_private.csv']:
            if sha(source.parent/name)!=summary['output_sha256'][name]: raise ValueError('Dataset changed')
        metadata=read_csv(source.parent/'analysis_metadata_private.csv')
        self.features={r['trial_id']:r for r in read_csv(source.parent/'predictors_private.csv')}
        ocular = self.bundle.manifest.get('model_family') == 'ocular_svr'
        self.processing_audit = {}
        if ocular:
            from tactisense.preprocessing.eeg_ica_cleaning import safe_child
            sources = self.bundle.manifest['source_files']
            for item in sources.values():
                if sha(safe_child(ROOT,item['path'])) != item['sha256']:
                    raise ValueError('Ocular model feature/evaluation source changed')
            feature_rows=read_csv(safe_child(ROOT,sources['feature_source']['path']))
            self.features={r['trial_id']:r for r in feature_rows}
            audit_rows=json.loads(safe_child(ROOT,sources['preprocessing_audit_source']['path']).read_text(encoding='utf-8'))
            self.processing_audit={r['trial_id']:r for r in audit_rows}
            expected_ids={r['trial_id'] for r in metadata}
            if (len(feature_rows)!=352 or set(self.features)!=expected_ids
                    or len(audit_rows)!=352 or set(self.processing_audit)!=expected_ids):
                raise ValueError('Ocular feature/audit coverage is incomplete')
        timings=read_csv(ROOT/'data/derived/eeg_timing_v3/trial_timing_private.csv')
        lookup={f"{r['participant_id']}_{r['condition']}_T{int(r['trial_position']):02d}_{r['object_code']}":r for r in timings}
        self.known={}; self.cases=[]
        for row in metadata:
            timing=lookup[row['trial_id']]
            if timing['sha256']!=row['source_sha256'] or any(timing[k]!=row[k] for k in ['reference_start_sample','touch_start_sample','touch_end_sample']):
                raise ValueError('Timing and frozen metadata differ')
            self.known.setdefault(row['source_sha256'],[]).append(dict(row,timing=timing))
        if ocular:
            mlpath=safe_child(ROOT,self.bundle.manifest['source_files']['comparison_summary_source']['path'])
        else:
            mlpath=ROOT/'data/derived'/pointer['ml_summary']
            if sha(mlpath)!=pointer['ml_summary_sha256']: raise ValueError('LOSO summary changed')
        ml=json.loads(mlpath.read_text(encoding='utf-8')); mr=mlpath.parent
        if self.bundle.manifest.get('post_hoc_selection') and self.bundle.manifest['comparison_summary_sha256']!=sha(mlpath):
            raise ValueError('Selected model and historical comparison differ')
        for name in ['predictions_private.csv','performance_summary.csv']:
            if sha(mr/name)!=ml['output_sha256'][name]: raise ValueError('LOSO source changed')
        self.replay={}
        for r in read_csv(mr/'predictions_private.csv'):
            if r['model']==self.target_models[r['dimension']]: self.replay.setdefault(r['trial_id'],{})[r['dimension']]=r
        self.performance=[{k:r[k] for k in ['dimension','model','mae_mean','rmse_mean']} for r in read_csv(mr/'performance_summary.csv')]
        # The example menu uses coded labels and keeps recording names private.
        if ocular:
            metadata_by_id = {row['trial_id']: row for row in metadata}
            example_rows = [metadata_by_id[trial_id] for trial_id in OCULAR_DEMO_TRIAL_IDS]
        else:
            example_rows = [
                next(row for row in metadata if row['condition'] == condition and row['object_code'] == obj)
                for condition, obj in [('blindfolded', 'O01'), ('eyes_open', 'O01'), ('blindfolded', 'O06')]
            ]
        for row in example_rows:
            record=next(r for r in self.known[row['source_sha256']] if r['trial_id']==row['trial_id'])
            self.cases.append(record)

    @property
    def target_models(self):
        return self.bundle.manifest.get('model_by_target',{d:'ridge' for d in DIMENSIONS})

    @property
    def selected(self):
        return self.bundle.manifest.get('post_hoc_selection',False)

    @property
    def selection_note(self):
        return self.bundle.manifest.get('selection_note',SELECTION_NOTE) if self.selected else ''

    def status(self):
        svr_preview = self.bundle.manifest.get('model_family') == 'svr_only_preview'
        ocular = self.bundle.manifest.get('model_family') == 'ocular_svr'
        return dict(ready=True,model_id=self.bundle.model_id,
                    model_family='SVR · ocular-only preprocessing' if ocular else 'SVR only · preview' if svr_preview else 'SVR + Random Forest · per-target selection' if self.selected else 'Ridge · fixed linear baseline',
                    svr_only_preview=svr_preview,
                    ocular_svr=ocular,preprocessing_id=self.bundle.manifest.get('preprocessing_id','filter_only'),
                    target_models=self.target_models,post_hoc_selection=self.selected,
                    selection_note=self.selection_note,
                    training_participants=22,training_trials=352,targets=list(DIMENSIONS),limitation=LIMITATION,
                    performance=self.performance,examples=[dict(id=str(i),label=('Blindfolded' if r['condition']=='blindfolded' else 'Eyes open')+' · '+r['object_code']) for i,r in enumerate(self.cases)])

    def result(self,path,timing,timing_source,known_record=None):
        content_hash=sha(path)
        ocular=self.bundle.manifest.get('model_family')=='ocular_svr'
        features,plot,signal=(extract(path,timing,preprocessing=self.bundle.manifest['preprocessing_id'])
                              if ocular else extract(path,timing))
        known=self.known.get(content_hash,[])
        if known_record is not None: known=[known_record]
        exact=[r for r in known if all(int(r[k])==timing[k] for k in ['reference_start_sample','touch_start_sample','touch_end_sample'])]
        actual=None; scope='unmatched_file'; source='final_bundle'; seen=content_hash in self.bundle.training_hashes
        if len(exact)==1:
            record=exact[0]; saved=self.features[record['trial_id']]
            expected=np.array([float(saved[f]) for f in self.bundle.manifest['features']])
            np.testing.assert_allclose(features,expected,rtol=1e-8,atol=1e-9)
            if ocular and signal['preprocessing']['status']!=self.processing_audit[record['trial_id']]['status']:
                raise ValueError('Known-recording preprocessing status differs from frozen evaluation')
            scores=self.replay[record['trial_id']]
            if set(scores)!=set(DIMENSIONS) or any(r['prediction']=='' for r in scores.values()):
                raise ValueError('Held-out replay incomplete')
            predicted={d:float(scores[d]['prediction']) for d in DIMENSIONS}
            actual={d:float(scores[d]['actual']) for d in DIMENSIONS}
            scope='held_out_replay'; source='saved_selected_models_loso' if self.selected else 'saved_ridge_loso'
            if self.bundle.manifest.get('model_family') == 'svr_only_preview': source='saved_svr_loso'
            if ocular: source='saved_ocular_svr_loso'
        else:
            result=self.bundle.predict(features)[0]
            predicted={d:float(v) for d,v in zip(DIMENSIONS,result,strict=True)}
            if seen: scope='training_file_modified_timing'
        outside=int(np.sum((features<self.bundle.arrays['minimum'])|(features>self.bundle.arrays['maximum'])))
        warnings=['Filtered EEG may still contain movement, muscle or other artifacts. This application does not provide clinical judgments.']
        if ocular:
            p=signal['preprocessing']
            warnings.append('Experimental ocular-only preprocessing; muscle components are retained and artifact-free EEG is not certified.')
            if p['status']=='ica_candidate_experimental':
                warnings.append(f"Eye-labelled candidate components removed: {len(p['applied_components'])}. This is not independently verified artifact correction.")
            elif p['status']=='car_only_no_agreed_artifact':
                warnings.append('No eye candidate met the fixed rule; average-reference data retained.')
            else:
                warnings.append('Preprocessing fallback: '+p['status']+'. '+p['reason'])
        if self.selected: warnings.append(self.selection_note)
        if timing_source=='user_confirmed_manual': warnings.append('Timing was confirmed by the user; physical contact onset and offset have not been independently verified.')
        if signal['import_warning_count']: warnings.append('The EDF reader issued warnings. Check the original export format.')
        if signal['max_raw_peak_to_peak_uv']>150:
            warnings.append('Raw peak-to-peak amplitude exceeds 150 microvolts in the analysis interval. This exploratory flag does not prove the trial is unusable; no data were automatically excluded.')
        if outside: warnings.append(f'{outside}/140 features fall outside the training minimum-maximum range. This is not a calibrated confidence score.')
        if scope=='unmatched_file': warnings.append('This file does not match a training recording; whether it belongs to a new participant is unverified.')
        if scope=='training_file_modified_timing': warnings.append('This recording was used for training and its timing has changed. This is an in-sample demonstration, not an independent test.')
        if any(v<0 or v>5 for v in predicted.values()): warnings.append('Some raw predictions are outside 0-5. Values are not clipped; visual bars are limited to the 0-5 range.')
        return dict(created_utc=datetime.now(timezone.utc).isoformat(),scope=scope,prediction_source=source,
                    model_id=self.bundle.model_id,model_family=self.bundle.manifest.get('model_family','ridge'),file_sha256=content_hash,
                    target_models=self.target_models,post_hoc_selection=self.selected,
                    selection_note=self.selection_note,
                    training_file_recognised=seen,predictions=predicted,actual=actual,timing_source=timing_source,
                    timing={k:timing[k] for k in ['reference_start_seconds','touch_start_seconds','touch_end_seconds']},
                    signal=signal,plot=plot,warnings=warnings,features_outside_training_range=outside,
                    limitation=LIMITATION,predictions_clipped=False)

    def demo(self,example):
        if example not in [str(i) for i in range(len(self.cases))]: raise ValueError('Example not found.')
        row=self.cases[int(example)]; t=row['timing']
        base=(ROOT/'data/raw_eeg').resolve(); path=(base/t['source_file']).resolve()
        if not path.is_relative_to(base) or not path.is_file() or sha(path)!=row['source_sha256']:
            raise ValueError('The example source recording is missing or has changed.')
        timing={k:(int(t[k]) if k.endswith('_sample') else float(t[k])) for k in ['reference_start_sample','touch_start_sample','touch_end_sample','reference_start_seconds','touch_start_seconds','touch_end_seconds']}
        return self.result(path,timing,'frozen_verified_timing',row)

    def upload(self,payload):
        content=decode_file(payload.get('edf'))
        with tempfile.TemporaryDirectory(prefix='eeg-prototype-') as folder:
            path=Path(folder)/'recording.edf'; path.write_bytes(content)
            header=inspect_edf(path)
            timing,source=choose_timing(payload.get('mode'),payload.get('markers'),payload.get('touch'),payload.get('stop'),payload.get('confirmed'),header['duration_seconds'])
            return self.result(path,timing,source)


def make_server(app,port=8765):
    token=secrets.token_urlsafe(32)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass

        def send(self,status,body,content_type='application/json; charset=utf-8'):
            if not isinstance(body,bytes): body=json.dumps(body,ensure_ascii=False,allow_nan=False).encode('utf-8')
            self.send_response(status); self.send_header('Content-Type',content_type)
            self.send_header('Content-Length',str(len(body))); self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff'); self.send_header('X-Frame-Options','DENY')
            self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers(); self.wfile.write(body)

        def local_request(self):
            actual_port=self.server.server_port
            host=self.headers.get('Host','')
            if host not in [f'127.0.0.1:{actual_port}',f'localhost:{actual_port}']: return False
            origin=self.headers.get('Origin')
            return origin is None or origin in [f'http://127.0.0.1:{actual_port}',f'http://localhost:{actual_port}']

        def do_GET(self):
            if not self.local_request(): return self.send(403,dict(error='Only same-origin local requests are accepted.'))
            path=urlsplit(self.path).path
            if path=='/api/status': return self.send(200,dict(app.status(),token=token))
            static={'/':('index.html','text/html; charset=utf-8'),'/app.css':('app.css','text/css; charset=utf-8'),'/app.js':('app.js','text/javascript; charset=utf-8')}
            if path not in static: return self.send(404,dict(error='Page not found.'))
            name,kind=static[path]; self.send(200,(STATIC/name).read_bytes(),kind)

        def do_POST(self):
            if not self.local_request() or not secrets.compare_digest(self.headers.get('X-Prototype-Token',''),token):
                return self.send(403,dict(error='Invalid request origin or token. Refresh the local page.'))
            if urlsplit(self.path).path not in ['/api/predict','/api/demo']:
                return self.send(404,dict(error='Endpoint not found.'))
            try: length=int(self.headers.get('Content-Length','0'))
            except ValueError: return self.send(400,dict(error='Invalid request length.'))
            if not 0<length<=MAX_BODY or self.headers.get('Transfer-Encoding'):
                return self.send(413,dict(error='The request is empty or exceeds the size limit.'))
            if self.headers.get_content_type()!='application/json':
                return self.send(415,dict(error='Only JSON requests are accepted.'))
            try:
                self.connection.settimeout(30)
                payload=json.loads(self.rfile.read(length))
                if not isinstance(payload,dict): raise ValueError('Invalid request format.')
                with app.lock:
                    result=app.demo(str(payload.get('example',''))) if urlsplit(self.path).path=='/api/demo' else app.upload(payload)
                self.send(200,result)
            except (ValueError,KeyError,TypeError,UnicodeError) as error:
                self.send(400,dict(error=str(error) if isinstance(error,ValueError) else 'Invalid file or request format.'))
            except Exception:
                self.send(500,dict(error='Processing failed. Check the EDF and model bundle. No partial predictions were returned or original files modified.'))
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    server.daemon_threads=True
    return server


def serve(model=RIDGE_MODEL,port=8765):
    if not 0<port<65536: raise ValueError('Port must be 1..65535')
    app=Prototype(model)
    server=make_server(app,port)
    print(f'EEG prototype ready: http://127.0.0.1:{server.server_port}',flush=True)
    print('Local offline research demo; Ctrl+C to stop. No cloud upload.',flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
    return 0


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,default=RIDGE_MODEL); parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args(); raise SystemExit(serve(args.model,args.port))
