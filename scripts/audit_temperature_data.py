
import json
import re
import sys
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

DATASET_PATH = BASE_DIR / "data" / "processed" / "train.jsonl"
OUTPUT_PATH = BASE_DIR / "data" / "evaluation" / "temperature_audit.json"

TEMPERATURE_PATTERNS = {
    "celsius": re.compile(
        r"\b\d+(?:\.\d+)?\s*(?:degrees?\s*)?(?:°\s*)?"
        r"(?:celsius|centigrade)\b|\b\d+(?:\.\d+)?\s*°\s*C\b",
        re.IGNORECASE,
    ),
    "fahrenheit": re.compile(
        r"\b\d+(?:\.\d+)?\s*(?:degrees?\s*)?(?:°\s*)?"
        r"fahrenheit\b|\b\d+(?:\.\d+)?\s*°\s*F\b",
        re.IGNORECASE,
    ),
    "kelvin": re.compile(
        r"\b\d+(?:\.\d+)?\s*(?:degrees?\s*)?(?:°\s*)?"
        r"kelvin\b|\b\d+(?:\.\d+)?\s*K\b",
        re.IGNORECASE,
    ),
}

ACADEMIC_DEGREE = re.compile(
    r"\b(?:associate|bachelor|master|doctoral|academic|university)"
    r"\s+(?:of\s+)?degrees?\b|\bdegrees?\s+(?:in|from)\b",
    re.IGNORECASE,
)


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    document_count = 0
    temperature_document_count = Counter()
    temperature_match_count = Counter()
    academic_degree_documents = 0

    annotation_overlap_count = Counter()
    annotated_label_counts = Counter()
    examples = []

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            record = json.loads(line)
            document_count += 1

            text = record.get("text", "")
            entities = record.get("entities", [])

            if ACADEMIC_DEGREE.search(text):
                academic_degree_documents += 1

            for category, pattern in TEMPERATURE_PATTERNS.items():
                matches = list(pattern.finditer(text))

                if not matches:
                    continue

                temperature_document_count[category] += 1
                temperature_match_count[category] += len(matches)

                for match in matches:
                    overlapping_labels = []

                    for entity in entities:
                        start = entity.get("start", -1)
                        end = entity.get("end", -1)
                        label = entity.get("label", "unknown")

                        annotated_label_counts[label] += 0

                        if start < match.end() and end > match.start():
                            overlapping_labels.append(label)
                            annotation_overlap_count[
                                (category, label)
                            ] += 1

                    if len(examples) < 50:
                        examples.append({
                            "line": line_number,
                            "category": category,
                            "matched_text": match.group(),
                            "context": text[
                                max(0, match.start() - 60):
                                min(len(text), match.end() + 60)
                            ],
                            "overlapping_labels": overlapping_labels,
                        })

    results = {
        "documents_scanned": document_count,
        "academic_degree_documents": academic_degree_documents,
        "temperature_document_counts": dict(
            temperature_document_count
        ),
        "temperature_match_counts": dict(
            temperature_match_count
        ),
        "annotation_overlaps": {
            f"{category}:{label}": count
            for (category, label), count
            in annotation_overlap_count.items()
        },
        "examples": examples,
    }

    print("\n========== TEMPERATURE DATA AUDIT ==========")
    print(f"Documents scanned: {document_count}")
    print(f"Academic-degree documents: {academic_degree_documents}")

    for category in TEMPERATURE_PATTERNS:
        print(
            f"{category.title()}: "
            f"{temperature_document_count[category]} documents, "
            f"{temperature_match_count[category]} matches"
        )

    print("\nAnnotation overlaps:")

    if annotation_overlap_count:
        for (category, label), count in annotation_overlap_count.items():
            print(f"{category} / {label}: {count}")
    else:
        print("No overlapping annotations found.")

    print("\nExample matches:")

    for example in examples[:20]:
        print(
            f"Line {example['line']} | "
            f"{example['category']} | "
            f"{example['matched_text']!r} | "
            f"Labels: {example['overlapping_labels']}"
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print(f"\nReport saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
