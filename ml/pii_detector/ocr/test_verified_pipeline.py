
import re
from pathlib import Path

from ml.pii_detector.ocr.ocr_pipeline import OCRPipeline

IMAGE_PATH = Path("ml/pii_detector/ocr/browser_test.png")
OUTPUT_PATH = Path(
    "ml/pii_detector/ocr/browser_test_verified_redacted.png"
)


def mock_pii_detector(text):
    patterns = {
        "EMAIL": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "PHONE": r"\b\d{10}\b",
        "CREDIT_CARD": r"\b(?:\d[ -]?){13,19}\b"
    }

    detections = []

    for label, pattern in patterns.items():
        for match in re.finditer(pattern, text):
            detections.append({
                "label": label,
                "start": match.start(),
                "end": match.end(),
                "confidence": 0.99
            })

    return detections


def main():
    pipeline = OCRPipeline(gpu=False)

    print("\n========== OCR RECONSTRUCTION DIAGNOSTIC ==========")

    raw_detections = pipeline.extract_text(IMAGE_PATH)

    text, segments, confidence = pipeline.reconstruct_text(
        raw_detections
    )

    print("\nReconstructed text:")
    print(repr(text))

    print("\nIndividual OCR segments:")
    for segment in segments:
        print(
            f"Text={segment['text']!r} | "
            f"Start={segment['start']} | "
            f"End={segment['end']}"
        )

    print("\nDetected PII spans:")
    print(mock_pii_detector(text))

    print("\n========== VERIFIED PIPELINE ==========")

    result = pipeline.process_verified(
        image_path=IMAGE_PATH,
        output_path=OUTPUT_PATH,
        pii_detector=mock_pii_detector,
        method="black"
    )

    print("Verified:", result["verified"])
    print("PII count:", result["pii_count"])
    print("Redacted segments:", result["redacted_segment_count"])
    print("Sanitized text:")
    print(result["sanitized_text"])

    print("\nDiagnostic completed.")


if __name__ == "__main__":
    main()
