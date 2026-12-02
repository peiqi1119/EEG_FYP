import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tactisense.preprocessing.eeg_quality import EEG_CHANNELS, load_trial, longest_constant_run, signal_metrics


class QualityTests(unittest.TestCase):
    def test_edf_reader_calibration_channel_order_and_source_hash(self):
        labels = list(reversed(EEG_CHANNELS))
        count = len(labels)

        def field(value, size):
            return str(value).encode("ascii").ljust(size, b" ")

        fixed = (field(0, 8) + field("", 80) + field("", 80) + field("01.01.26", 8)
                 + field("00.00.00", 8) + field(256 * (count + 1), 8) + field("", 44)
                 + field(14, 8) + field(1, 8) + field(count, 4))
        headers = b"".join(field(label, 16) for label in labels)
        for value, width in (("", 80), ("uV", 8), (-100, 8), (100, 8),
                             (-32768, 8), (32767, 8), ("", 80), (128, 8), ("", 32)):
            headers += b"".join(field(value, width) for _ in labels)
        record = b"".join(np.full(128, labels.index(label), dtype="<i2").tobytes() for label in labels)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "known.edf"
            path.write_bytes(fixed + headers + record * 14)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            data, _, _ = load_trial(path, digest)
            self.assertEqual(data.shape, (14, 1792))
            short, _, _ = load_trial(path, digest, stop_sample=512)
            self.assertEqual(short.shape, (14, 512))
            with self.assertRaises(ValueError):
                load_trial(path, digest, stop_sample=1793)
            for index, label in enumerate(EEG_CHANNELS):
                expected = (labels.index(label) + 32768) * 200 / 65535 - 100
                np.testing.assert_allclose(data[index], expected, atol=1e-10)
            with self.assertRaises(ValueError):
                load_trial(path, "wrong_hash")

    def test_constant_run_counts_samples_not_differences(self):
        self.assertEqual(longest_constant_run(np.array([1, 1, 1, 2, 3, 3])), 3)
        self.assertEqual(longest_constant_run(np.arange(128)), 1)
        self.assertEqual(longest_constant_run(np.array([])), 0)
        self.assertTrue(signal_metrics(np.zeros(128))["review_constant_run"])
        self.assertFalse(signal_metrics(np.zeros(127))["review_constant_run"])

    def test_raw_metrics_keep_offset_separate_from_range(self):
        result = signal_metrics(np.array([4000.0, 4001.0, 3999.0]))
        self.assertEqual(result["mean_uv"], 4000)
        self.assertEqual(result["peak_to_peak_uv"], 2)
        self.assertEqual(result["max_step_uv"], 2)
        self.assertEqual(result["nonfinite_samples"], 0)

    def test_nonfinite_values_are_not_silently_omitted(self):
        result = signal_metrics(np.array([1.0, np.nan, np.inf]))
        self.assertEqual(result["nonfinite_samples"], 2)
        self.assertEqual(result["peak_to_peak_uv"], "")


if __name__ == "__main__":
    unittest.main()
