import tempfile
import unittest
from pathlib import Path

from tactisense.ingestion.eeg_audit import EEG_CHANNELS, apply_recording_correction, normalise_name, parse_filename, read_edf_header


class EEGAuditTests(unittest.TestCase):
    def test_confirmed_object_correction_checks_source_hash_and_old_label(self):
        correction = dict(source_file="sample.edf", sha256="confirmed_hash",
                          expected_object_code="O07", object_code="O04", reason="Confirmed by investigator")
        original = dict(source_file="sample.edf", sha256="confirmed_hash", object_code="O07")
        row = original.copy()
        self.assertEqual(apply_recording_correction(row, [correction]), correction["reason"])
        self.assertEqual(row["object_code"], "O04")
        for changed in (dict(original, sha256="changed"), dict(original, object_code="O08")):
            with self.assertRaises(ValueError):
                apply_recording_correction(changed, [correction])
        other = dict(original, source_file="other.edf")
        self.assertEqual(apply_recording_correction(other, [correction]), "")
        self.assertEqual(other["object_code"], "O07")

    def test_filename_variants_are_flagged_not_silently_fixed(self):
        common = "_EPOCX_123_2026.11.10T11.30.44+08.00.edf"
        regular = parse_filename("Sample_obj2_eyesOpen" + common)
        variant = parse_filename("Sample_ob2_eyeOpen" + common)
        self.assertFalse(regular["filename_variant"])
        self.assertTrue(variant["filename_variant"])
        self.assertTrue(parse_filename("Sample_Obj2_eyesOpen" + common)["filename_variant"])
        self.assertEqual(regular["object_code"], variant["object_code"])
        self.assertEqual(regular["condition"], variant["condition"])
        with self.assertRaises(ValueError):
            parse_filename("Sample_obj9_eyesOpen" + common)

    def test_name_normalisation_is_not_fuzzy_alias_matching(self):
        self.assertEqual(normalise_name("Sample Name_"), normalise_name("samplename"))
        self.assertNotEqual(normalise_name("unrelated"), normalise_name("Sample Name"))

    def test_edf_exact_channel_selection_payload_and_sampling(self):
        labels = [*EEG_CHANNELS, "CQ_AF3"]
        count = len(labels)

        def field(value, size):
            return str(value).encode("ascii").ljust(size, b" ")

        fixed = (field(0, 8) + field("", 80) + field("", 80) + field("01.01.26", 8)
                 + field("00.00.00", 8) + field(256 * (count + 1), 8) + field("", 44)
                 + field(14, 8) + field(1, 8) + field(count, 4))
        headers = b"".join(field(label, 16) for label in labels)
        headers += b" " * (80 * count)  # transducers
        headers += b"".join(field("uV", 8) for _ in labels)
        headers += b" " * (4 * 8 * count + 80 * count)  # scaling and prefilters
        headers += b"".join(field(128 if i < 14 else 1, 8) for i in range(count))
        headers += b" " * (32 * count)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.edf"
            path.write_bytes(fixed + headers + b"\0" * (14 * 2 * (14 * 128 + 1)))
            result = read_edf_header(path)
            self.assertTrue(result["eeg_header_valid"])
            self.assertTrue(result["payload_size_valid"])
            self.assertEqual(result["eeg_rates_hz"], "128.0")
            self.assertEqual(result["duration_seconds"], 14)
            path.write_bytes(fixed + headers)
            self.assertFalse(read_edf_header(path)["payload_size_valid"])
            path.write_bytes(b"short")
            with self.assertRaises(ValueError):
                read_edf_header(path)


if __name__ == "__main__":
    unittest.main()
