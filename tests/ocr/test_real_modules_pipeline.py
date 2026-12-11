"""REAL ocr_pipeline + REAL EasyOCRDetector wrapper + REAL OCRPIIBridge + REAL ImageRedactor
(real OpenCV masking and pixel verification) on a synthetic image.

What is FAKE here, on purpose and on every machine:
  * the OCR engine: `easyocr.Reader.readtext` is replaced by FakeReader, which "reads" canned
    boxes and, like a real engine, cannot read a box that has been painted black.
  * the PII detector: a regex test double, NOT Medha's detector.
So this proves the OCR-side plumbing. It does NOT prove real EasyOCR accuracy or Medha's model.
"""
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

try:
    import easyocr  # noqa: F401  (real package present: it is patched below, never used)
except ImportError:
    sys.modules["easyocr"] = types.SimpleNamespace(Reader=None)   # import-only stand-in

from ml.pii_detector.ocr import easyocr_detector, ocr_pipeline  # noqa: E402

TEXTS = ["Contact", "alice.test@example.com", "today"]
# one word per line, so reconstruct_text separates them with newlines
BOXES = [(10, 10, 80, 30), (10, 50, 250, 70), (10, 90, 70, 110)]   # x1, y1, x2, y2
CONF = 0.95


def box_polygon(x1, y1, x2, y2):
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def make_image(path):
    image = np.full((130, 420, 3), 255, np.uint8)
    for x1, y1, x2, y2 in BOXES:                       # grey "ink" inside each word box
        cv2.rectangle(image, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), (90, 90, 90), -1)
    assert cv2.imwrite(str(path), image)


class FakeReader:
    """Reads a canned box only while its ink is still visible (not painted over)."""
    mask_has_no_effect = False

    def __init__(self, languages, gpu=False):
        pass

    def readtext(self, image_path):
        image = cv2.imread(str(image_path))
        out = []
        for text, (x1, y1, x2, y2) in zip(TEXTS, BOXES):
            region = image[y1 + 2:y2 - 1, x1 + 2:x2 - 1]
            if FakeReader.mask_has_no_effect or region.max() > 0:
                out.append((box_polygon(x1, y1, x2, y2), text, CONF))
        return out


def email_detector(text):
    return [{"start": m.start(), "end": m.end(), "label": "email"}
            for m in re.finditer(r"[\w.]+@[\w.]+", text)]


class RealModulesPipeline(unittest.TestCase):
    def setUp(self):
        FakeReader.mask_has_no_effect = False
        patcher = mock.patch.object(easyocr_detector, "easyocr", types.SimpleNamespace(Reader=FakeReader))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.src = Path(self.tmp.name) / "in.png"
        self.dst = Path(self.tmp.name) / "out.png"
        make_image(self.src)
        self.pipeline = ocr_pipeline.OCRPipeline()

    def test_email_is_masked_black_and_page_is_verified(self):
        result = self.pipeline.process_verified(self.src, self.dst, email_detector)
        self.assertTrue(result["verified"])
        self.assertEqual(result["pii_count"], 1)
        self.assertNotIn("alice.test@example.com", result["sanitized_text"])
        self.assertIn("Contact", result["sanitized_text"])

        out = cv2.imread(str(self.dst))
        x1, y1, x2, y2 = BOXES[1]
        self.assertTrue((out[y1:y2 + 1, x1:x2 + 1] == 0).all(), "email region must be pure black")
        a, b, c, d = BOXES[0]                          # neighbouring words stay visible
        self.assertGreater(out[b + 5:d - 5, a + 5:c - 5].max(), 0)

    def test_email_on_same_line_as_words_is_glued_and_page_blocks(self):
        """CHARACTERISATION of current behaviour, not a feature.
        reconstruct_text joins any segment containing '@' to its neighbours with no space (so an
        e-mail that OCR splits across boxes is still detected). On one line that makes the regex
        swallow the neighbouring words, every segment is masked, and the second pass finds no text,
        so the page is blocked. Over-masking and blocking is the fail-closed direction."""
        global BOXES
        saved = BOXES
        BOXES = [(10, 20, 80, 40), (90, 20, 330, 40), (340, 20, 400, 40)]
        try:
            make_image(self.src)
            with self.assertRaises(ValueError):
                self.pipeline.process_verified(self.src, self.dst, email_detector)
            self.assertFalse(self.dst.exists())
        finally:
            BOXES = saved

    def test_page_without_pii_is_released_unchanged_in_content(self):
        result = self.pipeline.process_verified(self.src, self.dst, lambda text: [])
        self.assertTrue(result["verified"])
        self.assertEqual(result["redacted_segment_count"], 0)

    def test_leak_in_second_pass_blocks_and_releases_no_image(self):
        FakeReader.mask_has_no_effect = True            # simulates redaction that fails to hide text
        with self.assertRaises(ValueError):
            self.pipeline.process_verified(self.src, self.dst, email_detector)
        self.assertFalse(self.dst.exists(), "no image may be released when verification fails")

    def test_unmappable_span_blocks(self):
        with self.assertRaises(ValueError):
            self.pipeline.process_verified(
                self.src, self.dst, lambda text: [{"start": 7, "end": 8, "label": "email"}])  # the space
        self.assertFalse(self.dst.exists())


if __name__ == "__main__":
    unittest.main()
