import unittest
import contextlib
import hashlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np

from tactisense.preprocessing.eeg_artifacts import measure_windows, run, scenario, window_bounds
from tactisense.ingestion.eeg_audit import EEG_CHANNELS, write_csv


class ArtifactScreenTests(unittest.TestCase):
    def test_pipeline_joins_real_timing_schema_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            pilot=root/'pilot'
            (pilot/'signals').mkdir(parents=True)
            timing=root/'timing.csv'
            row=dict(participant_id='P001',condition='eyes_open',trial_position=1,object_code='O01',
                     sha256='test-source',reference_start_sample=0,touch_start_sample=512,touch_end_sample=1792)
            write_csv(timing,[row],list(row))
            (pilot/'pilot_summary.json').write_text(json.dumps(dict(completed_trials=1,
                timing_manifest_sha256=hashlib.sha256(timing.read_bytes()).hexdigest())))
            identifier='P001_eyes_open_T01_O01'
            case=dict(trial_id=identifier,sha256='test-source',timing_source='actual_markers',record_samples=1792,
                      reference_start_sample=0,touch_start_sample=512,touch_end_sample=1792)
            write_csv(pilot/'pilot_cases_private.csv',[case],list(case))
            np.savez_compressed(pilot/'signals'/f'{identifier}.npz',filtered_uv=np.zeros((14,1792)),
                                channel_names=np.array(EEG_CHANNELS),sample_rate_hz=128,
                                reference_start_sample=0,touch_start_sample=512,touch_end_sample=1792)
            output=root/'screen'
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run(pilot,timing,output),0)
            result=json.loads((output/'screening_summary.json').read_text())
            self.assertEqual(len(result['scenarios']),6)
            self.assertEqual(result['automatically_excluded_trials'],0)
            self.assertFalse(result['parameters']['threshold_selected'])
            with self.assertRaises(ValueError):
                run(pilot,timing,output)
            timing.write_text('changed')
            with self.assertRaises(ValueError):
                run(pilot,timing,root/'other')

    def test_window_edges_short_period_and_invalid_settings(self):
        self.assertEqual(window_bounds(10, 600), [(10,266),(138,394),(266,522),(344,600)])
        self.assertEqual(window_bounds(10, 100), [(10,100)])
        for args in [(5,5),(-1,5),(0,5,0,1),(0,5,2,3)]:
            with self.assertRaises(ValueError):
                window_bounds(*args)

    def test_units_offset_invariance_and_exact_threshold(self):
        values = np.full((14,512), 4000.0)
        values[0,100] += 100
        periods = dict(reference=(0,256),touch=(256,512))
        metrics = measure_windows(values,periods)
        self.assertEqual(max(m["peak_to_peak_uv"] for m in metrics),100)
        self.assertEqual(scenario(metrics,periods,100)["flagged_channel_windows"],0)
        self.assertEqual(scenario(metrics,periods,99)["flagged_channel_windows"],1)
        self.assertEqual(metrics,measure_windows(values-4000,periods))

    def test_padding_crosses_period_boundary_without_joining_fragments(self):
        periods=dict(reference=(0,512),touch=(512,1792))
        metrics=[dict(start_sample=512,stop_sample=768,peak_to_peak_uv=200)]
        result=scenario(metrics,periods,100,64)
        self.assertEqual(result["reference_unflagged_counted_seconds"],3.5)
        self.assertEqual(result["touch_unflagged_counted_seconds"],7.5)
        self.assertEqual(result["review_status"],"not_reviewed")
        self.assertFalse(result["automatic_exclusion"])

    def test_any_channel_flags_common_time_and_tail_is_covered(self):
        values=np.zeros((14,1850))
        values[-1,-1]=250
        periods=dict(reference=(0,512),touch=(512,1850))
        metrics=measure_windows(values,periods)
        self.assertEqual(max(m["stop_sample"] for m in metrics),1850)
        self.assertGreater(scenario(metrics,periods,200)["flagged_channel_windows"],0)
        self.assertEqual(scenario(metrics,periods,300)["touch_unflagged_counted_seconds"],1338/128)

    def test_nonfinite_wrong_shape_and_bad_parameters_fail(self):
        for values in [np.zeros((13,512)),np.full((14,512),np.nan)]:
            with self.assertRaises(ValueError):
                measure_windows(values,dict(reference=(0,512)))
        with self.assertRaises(ValueError):
            measure_windows(np.zeros((14,512)),dict(reference=(0,513)))
        for limit,padding in [(0,0),(float("nan"),0),(100,-1)]:
            with self.assertRaises(ValueError):
                scenario([],dict(reference=(0,512),touch=(512,1792)),limit,padding)


if __name__ == "__main__":
    unittest.main()
