from .ocr_pipeline import OCRPipeline


IMAGE_PATH = "ml/pii_detector/ocr/browser_test.png"

OCR_OUTPUT_PATH = (
    "ml/pii_detector/ocr/ocr_results_pipeline.json"
)

REDACTED_OUTPUT_PATH = (
    "ml/pii_detector/ocr/browser_test_pipeline_redacted.png"
)


# Mock PII detector output.
#
# In the real system, this list will come from
# the teammate's PII detection module.
mock_pii_detections = [
    {
        "text": "sarah johnson@example.com",
        "label": "EMAIL",
        "confidence": 0.95,
        "bounding_box": [
            [569, 439],
            [771, 439],
            [771, 457],
            [569, 457]
        ]
    },
    {
        "text": "9876543210",
        "label": "PHONE",
        "confidence": 0.92,
        "bounding_box": [
            [567, 523],
            [655, 523],
            [655, 541],
            [567, 541]
        ]
    },
    {
        "text": "4111 1111 1111 1111",
        "label": "CREDIT_CARD",
        "confidence": 0.94,
        "bounding_box": [
            [567, 681],
            [705, 681],
            [705, 699],
            [567, 699]
        ]
    }
]


pipeline = OCRPipeline(
    gpu=False
)


detections = pipeline.process(
    image_path=IMAGE_PATH,
    ocr_output_path=OCR_OUTPUT_PATH,
    redaction_detections=mock_pii_detections,
    redacted_output_path=REDACTED_OUTPUT_PATH,
    redaction_method="black"
)


print()
print("=" * 60)
print("OCR PIPELINE TEST")
print("=" * 60)

print(f"OCR detections : {len(detections)}")
print(f"OCR JSON       : {OCR_OUTPUT_PATH}")
print(f"Redacted image : {REDACTED_OUTPUT_PATH}")

print("=" * 60)
print("Pipeline completed successfully.")