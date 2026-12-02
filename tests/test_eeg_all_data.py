import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tactisense.preprocessing.eeg_all_data import all_periods, run, sha
from tactisense.ingestion.eeg_audit import EEG_CHANNELS, read_csv, write_csv


class AllDataTests(unittest.TestCase):
    def test_whole_confirmed_periods_without_artifact_mask(self):
        row=dict(record_samples=62208,reference_start_sample=109,touch_start_sample=621,touch_end_sample=1934)
        self.assertEqual(all_periods(row),dict(reference=[[109,621]],touch=[[621,1934]]))
        with self.assertRaises(ValueError):
            all_periods(dict(row,touch_end_sample=70000))

    def test_flagged_and_previously_insufficient_trial_stays_included(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); prepared=root/'prepared'; prior=root/'prior'
            (prepared/'signals').mkdir(parents=True); prior.mkdir()
            signal=prepared/'signals/P001_eyes_open_T01_O01.npz'
            values=np.tile(400*np.sin(2*np.pi*10*np.arange(1792)/128),(14,1))
            np.savez_compressed(signal,filtered_uv=values,channel_names=np.array(EEG_CHANNELS),sample_rate_hz=128,
                                reference_start_sample=0,touch_start_sample=512,touch_end_sample=1792)
            row=dict(trial_id='P001_eyes_open_T01_O01',participant_id='P001',condition='eyes_open',trial_position=1,
                     object_code='O01',timing_source='actual_markers',record_samples=1792,
                     reference_start_sample=0,touch_start_sample=512,touch_end_sample=1792,
                     filtered_file='signals/'+signal.name,filtered_sha256=sha(signal),source_sha256='source')
            manifest=prepared/'processing_manifest_private.csv'
            write_csv(manifest,[row],list(row))
            (prepared/'processing_summary.json').write_text(json.dumps(dict(status='provisional_complete',completed_trials=1,
                errors=0,processing_manifest_sha256=sha(manifest))))
            old=dict(trial_id=row['trial_id'],source_sha256='source',classification='insufficient_under_automated_rules')
            write_csv(prior/'decisions_private.csv',[old],list(old))
            (prior/'handling_summary.json').write_text(json.dumps(dict(upstream_manifest_sha256=sha(manifest),
                decisions_sha256=sha(prior/'decisions_private.csv'))))
            flags=[dict(trial_id=row['trial_id'],threshold_uv=limit,padding_seconds=padding,flagged_channel_windows=100)
                   for limit in (100,150,200) for padding in (0.0,0.5)]
            write_csv(prepared/'scenario_durations_private.csv',flags,list(flags[0]))
            original=sha(signal)
            output=root/'output'
            with contextlib.redirect_stdout(io.StringIO()):
                run(prepared,prior,output,expected_trials=1)
            result=read_csv(output/'all_trials_private.csv')[0]
            self.assertEqual(result['included_for_all_data_analysis'],'True')
            self.assertEqual(result['amplitude_flag_in_any_scenario'],'True')
            self.assertEqual(result['quality_status'],'not_certified_artifact_free')
            self.assertEqual(result['prior_automated_classification'],'insufficient_under_automated_rules')
            self.assertEqual(sha(signal),original)
            self.assertEqual(json.loads((output/'intervals_private.json').read_text())[0]['selected_intervals_samples'],
                             dict(reference=[[0,512]],touch=[[512,1792]]))
            with self.assertRaises(ValueError):
                run(prepared,prior,output,expected_trials=1)
            signal.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                run(prepared,prior,root/'changed_output',expected_trials=1)


if __name__ == '__main__':
    unittest.main()
