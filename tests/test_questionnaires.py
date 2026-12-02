import tempfile
import unittest
import json
from unittest.mock import patch
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from tactisense.ingestion.questionnaires import CONFIRMED_RATINGS, DIMENSIONS, W, extract_document, load_confirmed_ratings, parse_rating, resolve_rating


class QuestionnaireTests(unittest.TestCase):
    def test_confirmed_annotation_is_scoped_to_exact_source_cell(self):
        source_hash, table, dimension, raw, value = 'synthetic_document_hash', 1, 'fear', '3 (synthetic note)', 3
        with patch.dict(CONFIRMED_RATINGS, {(source_hash, table, dimension, raw): value}, clear=True):
            self.assertEqual(resolve_rating(raw, source_hash, table, dimension),
                             (value, "investigator_confirmed_note_ignored"))
            for args in ((raw, "other_hash", table, dimension),
                         (raw, source_hash, table + 1, dimension),
                         (raw, source_hash, table, "stress"),
                         (raw + " edited", source_hash, table, dimension)):
                self.assertEqual(resolve_rating(*args), (None, "needs_review"))

    def test_private_confirmations_optional_and_validated(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'confirmations.json'
            self.assertEqual(load_confirmed_ratings(path), {})
            entry = dict(source_sha256='synthetic_hash', table_number=1, dimension='fear',
                         raw_rating='3 (synthetic note)', confirmed_rating=3)
            path.write_text(json.dumps([entry]), encoding='utf-8')
            self.assertEqual(load_confirmed_ratings(path), {('synthetic_hash',1,'fear','3 (synthetic note)'):3})
            path.write_text(json.dumps([entry,entry]), encoding='utf-8')
            with self.assertRaises(ValueError):
                load_confirmed_ratings(path)
            path.write_text(json.dumps([dict(entry,confirmed_rating=9)]), encoding='utf-8')
            with self.assertRaises(ValueError):
                load_confirmed_ratings(path)

    def test_rating_zero_and_ambiguity(self):
        self.assertEqual(parse_rating("__0__"), 0)
        self.assertEqual(parse_rating(" 5 "), 5)
        for text in ("", "___", "6", "-1", "2 or 3", "2.5"):
            self.assertIsNone(parse_rating(text))

    def document(self, path, invalid=False):
        root = ET.Element(W + "document")
        body = ET.SubElement(root, W + "body")

        def paragraph(parent, text):
            p = ET.SubElement(parent, W + "p")
            ET.SubElement(ET.SubElement(p, W + "r"), W + "t").text = text

        for condition, order in (("Blindfolded", range(8, 0, -1)), ("Eyes Open", range(1, 9))):
            paragraph(body, f"Section {'B' if condition == 'Blindfolded' else 'C'}: Rating ({condition})")
            for code in order:
                paragraph(body, f"Object Code: ___{code}___")
                table = ET.SubElement(body, W + "tbl")
                for values in [["No.", "Question", "Rating"]] + [
                    [str(i), question, "2 or 3" if invalid and i == 1 else "0"]
                    for i, question in enumerate(DIMENSIONS.values(), 1)
                ]:
                    row = ET.SubElement(table, W + "tr")
                    for value in values:
                        paragraph(ET.SubElement(row, W + "tc"), value)
        with ZipFile(path, "w") as archive:
            archive.writestr("word/document.xml", ET.tostring(root))

    def test_order_condition_reset_and_source_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.docx"
            self.document(path)
            trials, audit, issues = extract_document(path, "P001", "test.docx")
            self.assertFalse(issues)
            self.assertEqual(len(trials), 16)
            self.assertEqual(len(audit), 96)
            self.assertEqual((trials[0]["trial_position"], trials[0]["object_code"]), (1, "O08"))
            self.assertEqual((trials[8]["trial_position"], trials[8]["condition"]), (1, "eyes_open"))
            self.assertEqual(audit[0]["source_row"], 2)
            self.assertEqual(trials[0]["fear"], 0)

    def test_invalid_ratings_remain_missing(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.docx"
            self.document(path, invalid=True)
            trials, _, issues = extract_document(path, "P001", "test.docx")
            self.assertEqual(len(issues), 16)
            self.assertIsNone(trials[0]["fear"])
            self.assertEqual(trials[0]["validation_status"], "needs_review")


if __name__ == "__main__":
    unittest.main()
