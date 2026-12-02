import unittest
import contextlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np

from tactisense.preprocessing.eeg_artifacts import THRESHOLDS_UV, PADDING_SAMPLES
from tactisense.preprocessing.eeg_automated import classify, run, sha, strict_intervals
from tactisense.ingestion.eeg_audit import EEG_CHANNELS, read_csv, write_csv
from tactisense.preprocessing.eeg_pilot import PARAMETERS


class AutomatedHandlingTests(unittest.TestCase):
    def test_roundtrip_selected_intervals_provenance_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); batch=root/'batch'; pilot=root/'pilot'; quality=root/'quality'
            for folder in (batch/'signals',pilot,quality): folder.mkdir(parents=True)
            signal=batch/'signals/P001_eyes_open_T01_O01.npz'
            time=np.arange(1792)/128
            np.savez_compressed(signal,filtered_uv=np.tile(20*np.sin(2*np.pi*10*time),(14,1)),
                                channel_names=np.array(EEG_CHANNELS),sample_rate_hz=128,
                                raw_source_sha256='source',marker_sha256='marker',
                                reference_start_sample=0,touch_start_sample=512,touch_end_sample=1792)
            row=dict(trial_id='P001_eyes_open_T01_O01',participant_id='P001',condition='eyes_open',trial_position=1,
                     object_code='O01',timing_source='actual_markers',filtered_file='signals/'+signal.name,
                     filtered_sha256=sha(signal),source_sha256='source',marker_sha256='marker',record_samples=1792,
                     reference_start_sample=0,touch_start_sample=512,touch_end_sample=1792,import_warnings='')
            write_csv(batch/'processing_manifest_private.csv',[row],list(row))
            (batch/'processing_config.json').write_text(json.dumps(dict(filter=PARAMETERS)))
            (batch/'processing_summary.json').write_text(json.dumps(dict(status='provisional_complete',completed_trials=1,
                errors=0,processing_manifest_sha256=sha(batch/'processing_manifest_private.csv'),
                processing_config_sha256=sha(batch/'processing_config.json'),timing_manifest_sha256='timing')))
            (quality/'quality_summary.json').write_text(json.dumps(dict(timing_manifest_sha256='timing')))
            raw=dict(trial_id=row['trial_id'],sha256='source',nonfinite_samples=0,constant_run_channel_periods=0,import_warnings='')
            write_csv(quality/'trial_quality_private.csv',[raw],list(raw))
            (pilot/'PILOT_DRAFT_INTERVALS.json').write_text(json.dumps(dict(review_status='draft_incomplete',trials=[])))
            write_csv(pilot/'pilot_cases_private.csv',[],['trial_id','sha256'])
            before={p:sha(p) for p in root.rglob('*') if p.is_file()}
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run(batch,pilot,quality,root/'output',expected_trials=1),0)
            decision=read_csv(root/'output/decisions_private.csv')[0]
            self.assertEqual(decision['classification'],'meets_automated_rules')
            intervals=json.loads((root/'output/intervals_private.json').read_text())
            self.assertEqual(intervals[0]['selected_intervals_samples'],dict(reference=[[0,512]],touch=[[512,1792]]))
            self.assertEqual({p:sha(p) for p in before},before)
            with self.assertRaises(ValueError):
                run(batch,pilot,quality,root/'output',expected_trials=1)
            (pilot/'PILOT_DRAFT_INTERVALS.json').write_text(json.dumps(dict(review_status='draft_incomplete',trials=[dict(trial_id=row['trial_id'])])))
            write_csv(pilot/'pilot_cases_private.csv',[dict(trial_id=row['trial_id'],sha256='source')],['trial_id','sha256'])
            with contextlib.redirect_stdout(io.StringIO()):
                run(batch,pilot,quality,root/'held_output',expected_trials=1)
            held=json.loads((root/'held_output/intervals_private.json').read_text())[0]
            self.assertEqual(held['classification'],'uncertain')
            self.assertEqual(held['selected_intervals_samples'],{})
            self.assertEqual(read_csv(root/'held_output/selected_private.csv'),[])
            self.assertEqual(read_csv(root/'held_output/decisions_private.csv')[0]['human_review_status'],'not_reviewed')

    def scenarios(self,reference=4,touch=10):
        return [dict(threshold_uv=limit,padding_seconds=padding/128,
                     reference_unflagged_counted_seconds=reference,touch_unflagged_counted_seconds=touch)
                for limit in THRESHOLDS_UV for padding in PADDING_SAMPLES]

    def test_all_pass_all_fail_mixed_and_exact_thresholds(self):
        self.assertEqual(classify(self.scenarios(3,6))[0],"meets_automated_rules")
        self.assertEqual(classify(self.scenarios(2,10))[0],"insufficient_under_automated_rules")
        rows=self.scenarios(); rows[0]["touch_unflagged_counted_seconds"]=5.99
        self.assertEqual(classify(rows)[0],"uncertain")
        self.assertEqual(classify(rows)[2],5)

    def test_known_concern_overrides_pass_and_failure(self):
        for rows in (self.scenarios(),self.scenarios(0,0)):
            status,reason,_=classify(rows,"Open pilot concern")
            self.assertEqual(status,"uncertain")
            self.assertEqual(reason,"Open pilot concern")

    def test_missing_duplicate_or_invalid_scenarios_fail(self):
        for rows in [self.scenarios()[:-1],self.scenarios()+self.scenarios()[:1],
                     self.scenarios(float("nan"),10),self.scenarios(-1,10)]:
            with self.assertRaises(ValueError):
                classify(rows)
        rows=self.scenarios(); rows[-1]=rows[0]
        with self.assertRaises(ValueError):
            classify(rows)

    def test_strict_intervals_keep_gaps_and_any_channel_union(self):
        periods=dict(reference=(0,512),touch=(512,1792))
        metrics=[dict(peak_to_peak_uv=101,start_sample=512,stop_sample=768,channel="P7"),
                 dict(peak_to_peak_uv=200,start_sample=512,stop_sample=768,channel="AF3")]
        spans,flags=strict_intervals(metrics,periods)
        self.assertEqual(len(flags),2)
        self.assertEqual(spans["reference"],[(0,448)])
        self.assertEqual(spans["touch"],[(832,1792)])
        self.assertEqual(strict_intervals([dict(peak_to_peak_uv=100,start_sample=0,stop_sample=256)],periods)[1],[])


if __name__ == "__main__":
    unittest.main()
