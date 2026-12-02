import unittest

import numpy as np
from scipy import signal

from tactisense.preprocessing.eeg_pilot import FS, design_filter, filter_recording


class PilotTests(unittest.TestCase):
    def test_combined_cutoff_amplitude_is_half(self):
        _, response = signal.sosfreqz(design_filter(), worN=np.array([1.0, 45.0]), fs=FS)
        np.testing.assert_allclose(np.abs(response) ** 2, [0.5, 0.5], atol=1e-10)

    def test_dc_and_high_frequency_attenuation_preserves_in_band_signal(self):
        times = np.arange(20 * FS) / FS
        wanted = np.sin(2 * np.pi * 10 * times)
        raw = 4000 + wanted + np.sin(2 * np.pi * 60 * times)
        data = np.vstack((raw, raw * 2))
        original = data.copy()
        result = filter_recording(data)
        middle = slice(5 * FS, 15 * FS)
        self.assertLess(np.sqrt(np.mean((result[0, middle] - wanted[middle]) ** 2)), 0.01)
        np.testing.assert_allclose(result[1], 2 * result[0], atol=1e-8)
        np.testing.assert_array_equal(data, original)

    def test_noncausal_transient_and_invalid_input(self):
        data = np.zeros((1, 20 * FS))
        data[0, 8 * FS:9 * FS] = 100
        result = filter_recording(data)
        self.assertGreater(np.abs(result[0, 7 * FS:8 * FS]).max(), 1)
        for invalid in (np.zeros((1, 384)), np.array([[np.nan] * 512]), np.zeros(512)):
            with self.subTest(shape=invalid.shape), self.assertRaises(ValueError):
                filter_recording(invalid)


if __name__ == "__main__":
    unittest.main()
