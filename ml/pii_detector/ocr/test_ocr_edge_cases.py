
import tempfile
import unittest
from pathlib import Path

from ml.pii_detector.ocr.ocr_pipeline import OCRPipeline
from ml.pii_detector.ocr.pii_bridge import OCRPIIBridge


def make_detection(text, x1, y1=10, x2=None, confidence=0.95):
    if x2 is None:
        x2 = x1 + len(text) * 10

    return {
        "text": text,
        "bounding_box": [
            [x1, y1],
            [x2, y1],
            [x2, y1 + 20],
            [x1, y1 + 20]
        ],
        "confidence": confidence
    }


class TestOCREdgeCases(unittest.TestCase):

    def setUp(self):
        # Avoid initializing EasyOCR for unit tests.
        self.pipeline = OCRPipeline.__new__(OCRPipeline)

    # -----------------------------------------------------
    # TEST 1: EMAIL SPLIT ACROSS OCR BOXES
    # -----------------------------------------------------

    def test_email_split_across_boxes(self):
        detections = [
            make_detection("sarah", 10),
            make_detection("@example.com", 70)
        ]

        text, segments, confidence = (
            self.pipeline.reconstruct_text(detections)
        )

        self.assertEqual(text, "sarah@example.com")

        spans = [{
            "label": "EMAIL",
            "start": 0,
            "end": len(text),
            "confidence": 0.99
        }]

        mapped = OCRPIIBridge.map_spans_to_segments(
            segments,
            spans
        )

        self.assertEqual(len(mapped), 2)

        sanitized = self.pipeline._sanitize_text(
            text,
            mapped,
            segments
        )

        self.assertNotIn("sarah", sanitized)
        self.assertNotIn("example.com", sanitized)

    # -----------------------------------------------------
    # TEST 2: MULTIPLE PII ENTITIES IN ONE OCR BOX
    # -----------------------------------------------------

    def test_multiple_pii_in_one_box(self):
        text = "sarah@example.com 9876543210"

        detections = [
            make_detection(text, 10)
        ]

        reconstructed, segments, _ = (
            self.pipeline.reconstruct_text(detections)
        )

        email_start = reconstructed.index("sarah")
        email_end = email_start + len("sarah@example.com")

        phone_start = reconstructed.index("9876543210")
        phone_end = phone_start + len("9876543210")

        spans = [
            {
                "label": "EMAIL",
                "start": email_start,
                "end": email_end,
                "confidence": 0.99
            },
            {
                "label": "PHONE",
                "start": phone_start,
                "end": phone_end,
                "confidence": 0.99
            }
        ]

        mapped = OCRPIIBridge.map_spans_to_segments(
            segments,
            spans
        )

        self.assertEqual(len(mapped), 2)

        sanitized = self.pipeline._sanitize_text(
            reconstructed,
            mapped,
            segments
        )

        self.assertNotIn("sarah", sanitized)
        self.assertNotIn("9876543210", sanitized)
        self.assertIn("EMAIL", sanitized)
        self.assertIn("PHONE", sanitized)

    # -----------------------------------------------------
    # TEST 3: ONE PII ENTITY ACROSS MULTIPLE OCR BOXES
    # -----------------------------------------------------

    def test_pii_spanning_multiple_boxes(self):
        detections = [
            make_detection("sarah@", 10),
            make_detection("example.com", 80)
        ]

        text, segments, _ = (
            self.pipeline.reconstruct_text(detections)
        )

        self.assertEqual(text, "sarah@example.com")

        spans = [{
            "label": "EMAIL",
            "start": 0,
            "end": len(text),
            "confidence": 0.99
        }]

        mapped = OCRPIIBridge.map_spans_to_segments(
            segments,
            spans
        )

        self.assertEqual(len(mapped), 2)

        sanitized = self.pipeline._sanitize_text(
            text,
            mapped,
            segments
        )

        self.assertNotIn("sarah", sanitized)
        self.assertNotIn("example.com", sanitized)

    # -----------------------------------------------------
    # TEST 4: READING ORDER AND CHARACTER OFFSETS
    # -----------------------------------------------------

    def test_reading_order_and_offsets(self):
        detections = [
            make_detection("World", 100, y1=50),
            make_detection("Hello", 10, y1=10),
            make_detection("Again", 10, y1=50)
        ]

        text, segments, _ = (
            self.pipeline.reconstruct_text(detections)
        )

        self.assertEqual(text, "Hello\nAgain World")

        for segment in segments:
            extracted = text[
                segment["start"]:segment["end"]
            ]

            self.assertEqual(
                extracted,
                segment["text"]
            )

    # -----------------------------------------------------
    # TEST 5: INVALID PII SPANS MUST BE REJECTED
    # -----------------------------------------------------

    def test_invalid_pii_span(self):
        invalid_spans = [
            {
                "label": "EMAIL",
                "start": -1,
                "end": 5
            },
            {
                "label": "EMAIL",
                "start": 5,
                "end": 3
            },
            {
                "label": "EMAIL",
                "start": 0,
                "end": 100
            },
            {
                "label": "EMAIL",
                "start": True,
                "end": 5
            }
        ]

        for span in invalid_spans:
            with self.subTest(span=span):
                with self.assertRaises(ValueError):
                    self.pipeline._validate_spans(
                        [span],
                        text_length=20
                    )

    # -----------------------------------------------------
    # TEST 6: LOW OCR CONFIDENCE MUST BLOCK RELEASE
    # -----------------------------------------------------

    def test_low_confidence_blocks_pipeline(self):

        fake_detections = [
            make_detection(
                "Sensitive information",
                10,
                confidence=0.20
            )
        ]

        self.pipeline.extract_text = lambda path: fake_detections

        with tempfile.TemporaryDirectory() as directory:

            image_path = Path(directory) / "input.png"
            output_path = Path(directory) / "output.png"

            with self.assertRaisesRegex(
                ValueError,
                "Initial OCR confidence too low"
            ):
                self.pipeline.process_verified(
                    image_path=image_path,
                    output_path=output_path,
                    pii_detector=lambda text: [],
                    minimum_mean_ocr_confidence=0.50
                )

            self.assertFalse(output_path.exists())
    
    def test_low_individual_confidence_blocks_high_average(self):
        segments = [
            {"confidence": 0.95},
            {"confidence": 0.95},
            {"confidence": 0.95},
            {"confidence": 0.20}
        ]

        mean_confidence = sum(
            item["confidence"] for item in segments
        ) / len(segments)

        self.assertGreater(mean_confidence, 0.50)

        with self.assertRaisesRegex(
            ValueError,
            "OCR segment"
        ):
            self.pipeline._validate_ocr_confidence(
                segments,
                mean_confidence,
                minimum_mean=0.50,
                minimum_segment=0.60
            )



if __name__ == "__main__":
    unittest.main(verbosity=2)
