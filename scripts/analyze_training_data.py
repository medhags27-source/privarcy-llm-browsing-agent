
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = BASE_DIR / "data" / "processed" / "train.jsonl"
OUTPUT_PATH = BASE_DIR / "data" / "evaluation" / "training_data_analysis.json"

TEMPERATURE_TERMS = re.compile(
    r"\b(?:celsius|centigrade|fahrenheit|kelvin)\b|"
    r"\bdegrees?\b",
    re.IGNORECASE
)


def analyse_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    label_counts = Counter()
    documents_per_label = Counter()
    domain_counts = Counter()
    document_type_counts = Counter()

    temperature_documents = []
    address_examples = defaultdict(list)
    annotation_errors = []

    total_documents = 0
    total_entities = 0
    empty_documents = 0

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                annotation_errors.append({
                    "line": line_number,
                    "error": str(error)
                })
                continue

            total_documents += 1

            text = record.get("text", "")
            entities = record.get("entities", [])

            if not entities:
                empty_documents += 1

            domain_counts[record.get("domain", "Unknown")] += 1

            document_type_counts[
                record.get("document_type", "Unknown")
            ] += 1

            labels_in_document = set()

            for entity in entities:
                total_entities += 1

                label = entity.get("label", "unknown")
                start = entity.get("start")
                end = entity.get("end")

                label_counts[label] += 1
                labels_in_document.add(label)

                # Validate annotation offsets.
                if (
                    not isinstance(start, int)
                    or not isinstance(end, int)
                    or start < 0
                    or end <= start
                    or end > len(text)
                ):
                    annotation_errors.append({
                        "line": line_number,
                        "error": "Invalid entity offsets",
                        "label": label,
                        "start": start,
                        "end": end
                    })
                    continue

                # Save sample street addresses.
                if (
                    label == "street_address"
                    and len(address_examples[label]) < 10
                ):
                    address_examples[label].append(
                        text[start:end]
                    )

            for label in labels_in_document:
                documents_per_label[label] += 1

            # Search complete document text for temperature terms.
            if TEMPERATURE_TERMS.search(text):
                temperature_documents.append({
                    "line": line_number,
                    "text": text[:300]
                })

    print("\n========== TRAINING DATA ANALYSIS ==========")
    print(f"Total documents: {total_documents}")
    print(f"Total entities: {total_entities}")
    print(f"Documents without entities: {empty_documents}")
    print(f"Unique PII labels: {len(label_counts)}")

    print("\n========== ENTITY DISTRIBUTION ==========")

    for label, count in label_counts.most_common():
        print(
            f"{label:40} "
            f"Entities: {count:6} | "
            f"Documents: {documents_per_label[label]:6}"
        )

    print("\n========== TEMPERATURE COVERAGE ==========")
    print(
        "Documents containing Celsius/Fahrenheit/Kelvin/"
        f"degree terms: {len(temperature_documents)}"
    )

    for item in temperature_documents[:10]:
        print(
            f"Line {item['line']}: {item['text']}"
        )

    print("\n========== STREET ADDRESS EXAMPLES ==========")

    for example in address_examples.get("street_address", []):
        print(f"- {example}")

    print("\n========== DOMAIN DISTRIBUTION ==========")

    for domain, count in domain_counts.most_common(15):
        print(f"{domain}: {count}")

    print("\n========== DOCUMENT TYPE DISTRIBUTION ==========")

    for document_type, count in document_type_counts.most_common(15):
        print(f"{document_type}: {count}")

    print("\n========== ANNOTATION VALIDATION ==========")
    print(f"Potential annotation/JSON errors: {len(annotation_errors)}")

    for error in annotation_errors[:20]:
        print(error)

    results = {
        "total_documents": total_documents,
        "total_entities": total_entities,
        "empty_documents": empty_documents,
        "unique_labels": len(label_counts),
        "entity_counts": dict(label_counts),
        "documents_per_label": dict(documents_per_label),
        "temperature_document_count": len(temperature_documents),
        "temperature_examples": temperature_documents[:50],
        "street_address_examples": address_examples.get(
            "street_address", []
        ),
        "domain_counts": dict(domain_counts),
        "document_type_counts": dict(document_type_counts),
        "annotation_errors": annotation_errors,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print(f"\nDetailed report saved to: {OUTPUT_PATH}")
    print("\nAnalysis completed.")


if __name__ == "__main__":
    analyse_dataset()
