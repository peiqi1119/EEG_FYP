import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tactisense.preprocessing.eeg_batch import process_trial, trial_id, validate_plan
from tactisense.preprocessing.eeg_pilot import filter_recording


class BatchTests(unittest.TestCase):
    def row(self):
        return dict(participant_id="P001",condition="eyes_open",trial_position="1",object_code="O01",
                    source_file="test.edf",sha256="test-source",marker_file="marker.csv",marker_sha256="",
                    timing_status="marker_resolved",timing_source="actual_markers",
                    reference_start_sample="0",touch_start_sample="512",touch_end_sample="1792")

    def test_plan_identity_hash_bounds_and_duplicates(self):
        row=self.row()
        match=dict(row,eeg_source_file=row["source_file"],eeg_sha256=row["sha256"])
        headers={"test.edf":dict(sha256="test-source",duration_seconds="21")}
        validate_plan([row],[match],headers,expected_count=1)
        for changed in [dict(row,sha256="changed"),dict(row,timing_status="unresolved"),
                        dict(row,touch_end_sample="99999")]:
            with self.assertRaises(ValueError):
                validate_plan([changed],[match],headers,expected_count=1)
        with self.assertRaises(ValueError):
            validate_plan([row,row],[match,match],headers,expected_count=2)
        with self.assertRaises(ValueError):
            validate_plan([row],[match],headers)

    def test_full_record_filtering_saved_separately_and_flags_only(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); signals=root/"signals"; signals.mkdir()
            marker=root/"marker.csv"; marker.write_text("touch,stop")
            row=self.row(); row["marker_sha256"]=hashlib.sha256(marker.read_bytes()).hexdigest()
            time=np.arange(21*128)/128
            raw=np.tile(4000+20*np.sin(2*np.pi*10*time),(14,1))
            raw[0,8*128:9*128]+=1000
            with patch("tactisense.preprocessing.eeg_batch.load_trial",return_value=(raw,[],0)) as reader:
                manifest,metrics,scenarios=process_trial(root,row,dict(duration_seconds="21"),signals)
            reader.assert_called_once_with(root/"test.edf","test-source",21*128)
            with np.load(root/manifest["filtered_file"],allow_pickle=False) as saved:
                self.assertEqual(saved["filtered_uv"].shape,(14,21*128))
                np.testing.assert_array_equal(saved["filtered_uv"],filter_recording(raw))
                self.assertEqual(str(saved["status"]),"provisional_not_artifact_cleaned")
            self.assertEqual(manifest["review_status"],"not_reviewed")
            self.assertFalse(manifest["automatic_exclusion"])
            self.assertEqual(len(scenarios),6)
            self.assertLessEqual(max(m["stop_sample"] for m in metrics),1792)
            self.assertEqual(hashlib.sha256(marker.read_bytes()).hexdigest(),row["marker_sha256"])
            with patch("tactisense.preprocessing.eeg_batch.load_trial",return_value=(raw,[],0)),self.assertRaises(ValueError):
                process_trial(root,row,dict(duration_seconds="21"),signals)

    def test_marker_change_stops_before_read_or_write(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); (root/"marker.csv").write_text("changed")
            with patch("tactisense.preprocessing.eeg_batch.load_trial") as reader,self.assertRaises(ValueError):
                process_trial(root,self.row(),dict(duration_seconds="21"),root)
            reader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
