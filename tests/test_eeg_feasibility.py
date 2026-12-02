import tempfile
import unittest
from pathlib import Path

import numpy as np

from tactisense.preprocessing.eeg_feasibility import array_metrics, edf_details, run


def make_edf(discontinuous=False):
    def field(value, size):
        return str(value).encode('ascii').ljust(size, b' ')
    fixed = (field(0, 8) + field('', 160) + field('01.01.26', 8) + field('00.00.00', 8)
             + field(512, 8) + field('EDF+D' if discontinuous else '', 44)
             + field(2, 8) + field(1, 8) + field(1, 4))
    headers = b''.join(field(v, w) for v, w in (
        ('AF3', 16), ('test electrode', 80), ('uV', 8), (-10, 8), (10, 8),
        (-100, 8), (100, 8), ('', 80), (4, 8), ('', 32)))
    values = np.array([-100, 0, 100, 20, 10, 30, 40, 50], dtype='<i2')
    return fixed + headers + values.tobytes()


class FeasibilityTests(unittest.TestCase):
    def test_rank_and_exact_constant_run(self):
        x = np.arange(256, dtype=float)
        m = array_metrics(np.stack([x, 2 * x]))
        self.assertEqual(m['numerical_rank'], 1)
        self.assertEqual(m['longest_exact_constant_seconds'], 1 / 128)
        self.assertEqual(array_metrics(np.ones((2, 256)))['numerical_rank'], 0)
        self.assertEqual(array_metrics(np.ones((2, 256)))['longest_exact_constant_seconds'], 2)

    def test_nonfinite_and_invalid_shape_fail(self):
        for data in (np.array([[np.nan, 1]]), np.ones(3), np.ones((2, 1))):
            with self.assertRaises(ValueError):
                array_metrics(data)

    def test_edf_calibration_records_and_digital_rails(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'test.edf'
            path.write_bytes(make_edf())
            result = edf_details(path)
            self.assertEqual(result['labels'], ['AF3'])
            self.assertEqual(result['records'], 2)
            np.testing.assert_allclose(result['physical']('AF3'), [-10, 0, 10, 2, 1, 3, 4, 5])
            self.assertEqual(int(np.isin(result['digital']['AF3'], [-100, 100]).sum()), 2)

    def test_discontinuous_and_truncated_edf_fail(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'test.edf'
            for data in (make_edf(True), make_edf()[:-2], b'bad'):
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    edf_details(path)

    def test_nonempty_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'existing'
            output.mkdir()
            sentinel = output / 'keep.txt'
            sentinel.write_text('keep', encoding='utf-8')
            with self.assertRaises(ValueError):
                run(Path(folder), output)
            self.assertEqual(sentinel.read_text(encoding='utf-8'), 'keep')


if __name__ == '__main__':
    unittest.main()
