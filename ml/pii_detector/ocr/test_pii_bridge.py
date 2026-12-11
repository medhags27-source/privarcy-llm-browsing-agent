
from ml.pii_detector.ocr.pii_bridge import OCRPIIBridge


ocr_segments = [
    {
        "index": 0,
        "text": "Contact: sarah@",
        "start": 0,
        "end": 15,
        "confidence": 0.95,
        "bounding_box": [
            [10, 10], [150, 10], [150, 35], [10, 35]
        ]
    },
    {
        "index": 1,
        "text": "example.com",
        "start": 16,
        "end": 27,
        "confidence": 0.93,
        "bounding_box": [
            [155, 10], [260, 10], [260, 35], [155, 35]
        ]
    }
]

pii_spans = [
    {
        "label": "EMAIL",
        "start": 9,
        "end": 27,
        "confidence": 0.97
    }
]

result = OCRPIIBridge.map_spans_to_segments(
    ocr_segments,
    pii_spans
)

print("Mapped segments:", len(result))

for detection in result:
    print(detection["label"], detection["segment_index"])

assert len(result) == 2
assert {item["segment_index"] for item in result} == {0, 1}

print("Bridge test passed!")
