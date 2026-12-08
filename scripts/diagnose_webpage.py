
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.main import nlp, detect_all_pii
from ml.pii_detector.regex_detector import detect_pii
from ml.pii_detector.address_guard import apply_guard
from backend.pii_policy import get_pii_action


INPUT_FILE = PROJECT_ROOT / "scripts" / "example_com_page.txt"


def show_detections(text, detections):
    if not detections:
        print("  No detections")
        return

    for item in detections:
        start = item["start"]
        end = item["end"]
        detected_text = text[start:end]

        sentence_start = max(
            text.rfind(".", 0, start),
            text.rfind("\n", 0, start),
            0
        )

        sentence_end = text.find(".", end)
        if sentence_end == -1:
            sentence_end = len(text)

        context = text[sentence_start:sentence_end + 1].strip()

        print(f"\n  Text:       {detected_text!r}")
        print(f"  Category:   {item['type']}")
        print(f"  Source:     {item['source']}")
        print(f"  Action:     {get_pii_action(item['type'])}")
        print(f"  Position:   {start}-{end}")
        print(f"  Context:    {context}")


def main():
    if not INPUT_FILE.exists():
        print(f"Input file not found: {INPUT_FILE}")
        print("Copy the webpage text into this file first.")
        return

    text = INPUT_FILE.read_text(encoding="utf-8")

    if not text.strip():
        print("The input file is empty.")
        return

    print("=" * 70)
    print("WEBPAGE PII DIAGNOSTIC")
    print("=" * 70)
    print(f"Characters analysed: {len(text)}")

    # 1. Raw spaCy detections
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

    # 2. Address guard
    kept_spacy, rejected_spacy = apply_guard(
        text,
        raw_spacy
    )

    # 3. Regex detections
    regex_results = [
        {
            "type": item["type"],
            "start": item["start"],
            "end": item["end"],
            "source": "regex"
        }
        for item in detect_pii(text)
    ]

    # 4. Final hybrid detections
    hybrid_results = detect_all_pii(text)

    print("\n1. RAW SPACY DETECTIONS")
    print(f"Count: {len(raw_spacy)}")
    show_detections(text, raw_spacy)

    print("\n2. REJECTED BY ADDRESS GUARD")
    print(f"Count: {len(rejected_spacy)}")
    show_detections(text, rejected_spacy)

    print("\n3. REGEX DETECTIONS")
    print(f"Count: {len(regex_results)}")
    show_detections(text, regex_results)

    print("\n4. FINAL HYBRID DETECTIONS")
    print(f"Count: {len(hybrid_results)}")
    show_detections(text, hybrid_results)

    print("\n5. CATEGORY SUMMARY")
    categories = {}

    for item in hybrid_results:
        label = item["type"]
        categories[label] = categories.get(label, 0) + 1

    for label, count in sorted(categories.items()):
        print(
            f"  {label}: {count} "
            f"(action={get_pii_action(label)})"
        )

    print("\nDiagnostic completed.")


if __name__ == "__main__":
    main()
