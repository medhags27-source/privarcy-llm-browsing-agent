
import sys
from pathlib import Path

# Add the project root to Python's import path.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.main import nlp, detect_all_pii
from ml.pii_detector.address_guard import apply_guard
from ml.pii_detector.regex_detector import detect_pii


TEST_CASES = [
    "The temperature is 25 degrees Celsius.",
    "Water boils at 100 degrees Celsius at sea level.",
    "The temperature is 25 Fahrenheit.",
    "The temperature is 25 Kelvin.",
    "The address is 221B Baker Street.",
    "Meet me at 42 Wallaby Way.",
]


def show_spans(text, detections):
    if not detections:
        print("  No detections")
        return

    for item in detections:
        start = item["start"]
        end = item["end"]

        print(
            f"  {item['type']}: "
            f"'{text[start:end]}' "
            f"[{start}:{end}] "
            f"source={item.get('source', 'unknown')}"
        )


def main():
    for text in TEST_CASES:
        print("\n" + "=" * 75)
        print("INPUT:", text)

        # 1. Original spaCy predictions
        doc = nlp(text)

        raw_spacy = [
            {
                "type": entity.label_,
                "start": entity.start_char,
                "end": entity.end_char,
                "source": "spacy"
            }
            for entity in doc.ents
        ]

        print("\n1. RAW SPACY DETECTIONS")
        show_spans(text, raw_spacy)

        # 2. Address guard
        kept, rejected = apply_guard(text, raw_spacy)

        print("\n2. KEPT SPACY DETECTIONS")
        show_spans(text, kept)

        print("\n3. REJECTED SPACY DETECTIONS")
        show_spans(text, rejected)

        # 3. Regex detections independently
        regex_results = [
            {
                "type": item["type"],
                "start": item["start"],
                "end": item["end"],
                "source": "regex"
            }
            for item in detect_pii(text)
        ]

        print("\n4. REGEX DETECTIONS")
        show_spans(text, regex_results)

        # 4. Final integrated detections
        final_results = detect_all_pii(text)

        print("\n5. FINAL MERGED DETECTIONS")
        show_spans(text, final_results)


if __name__ == "__main__":
    main()
