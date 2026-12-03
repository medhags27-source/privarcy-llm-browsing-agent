import json
from pathlib import Path

from backend.main import detect_all_pii


BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = BASE_DIR / "data" / "evaluation" / "realistic_test.jsonl"

# These labels mean the same entity type in our detector and annotations.
LABEL_ALIASES = {
    "email": "email",
    "phone": "phone",
    "phone_number": "phone",
    "credit_card": "credit_debit_card",
    "credit_debit_card": "credit_debit_card",
}


def normalize_label(label):
    label = str(label).strip().lower()
    return LABEL_ALIASES.get(label, label)


def calculate_metrics(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return precision, recall, f1


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {DATASET_PATH}"
        )

    expected_total = 0
    predicted_total = 0
    span_tp = 0
    strict_tp = 0
    label_mismatches = []
    missed_spans = []
    unexpected_spans = []

    document_count = 0

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            record = json.loads(line)
            document_count += 1

            text = record["text"]
            expected_entities = record.get("entities", [])

            predictions = detect_all_pii(text)

            expected_by_span = {}
            for entity in expected_entities:
                start = entity["start"]
                end = entity["end"]
                label = entity["label"]

                expected_by_span[(start, end)] = label

            predicted_by_span = {}
            for entity in predictions:
                start = entity["start"]
                end = entity["end"]
                label = entity.get("type", entity.get("label", "unknown"))

                predicted_by_span[(start, end)] = label

            expected_spans = set(expected_by_span)
            predicted_spans = set(predicted_by_span)

            matched_spans = expected_spans & predicted_spans
            missed = expected_spans - predicted_spans
            unexpected = predicted_spans - expected_spans

            expected_total += len(expected_spans)
            predicted_total += len(predicted_spans)
            span_tp += len(matched_spans)

            for span in matched_spans:
                expected_label = expected_by_span[span]
                predicted_label = predicted_by_span[span]

                if normalize_label(expected_label) == normalize_label(
                    predicted_label
                ):
                    strict_tp += 1
                else:
                    label_mismatches.append({
                        "document": line_number,
                        "value": text[span[0]:span[1]],
                        "expected": expected_label,
                        "predicted": predicted_label,
                    })

            for start, end in missed:
                missed_spans.append({
                    "document": line_number,
                    "value": text[start:end],
                    "expected": expected_by_span[(start, end)],
                })

            for start, end in unexpected:
                unexpected_spans.append({
                    "document": line_number,
                    "value": text[start:end],
                    "predicted": predicted_by_span[(start, end)],
                })

    # Span detection: correct complete text boundaries, regardless of label.
    span_fp = predicted_total - span_tp
    span_fn = expected_total - span_tp

    span_precision, span_recall, span_f1 = calculate_metrics(
        span_tp, span_fp, span_fn
    )

    # Strict entity evaluation: both boundaries and label must match.
    strict_fp = predicted_total - strict_tp
    strict_fn = expected_total - strict_tp

    entity_precision, entity_recall, entity_f1 = calculate_metrics(
        strict_tp, strict_fp, strict_fn
    )

    label_accuracy = strict_tp / span_tp if span_tp else 0.0

    print("\n========== REALISTIC PILOT EVALUATION ==========")
    print(f"Documents evaluated: {document_count}")
    print(f"Expected entities:   {expected_total}")
    print(f"Predicted entities:  {predicted_total}")

    print("\n--- 1. Span Detection (label-independent) ---")
    print(f"Correct spans: {span_tp}")
    print(f"Missed spans:  {span_fn}")
    print(f"Extra spans:   {span_fp}")
    print(f"Precision:     {span_precision * 100:.2f}%")
    print(f"Recall:        {span_recall * 100:.2f}%")
    print(f"F1 score:      {span_f1 * 100:.2f}%")

    print("\n--- 2. Entity Classification (strict span + label) ---")
    print(f"Correct entities: {strict_tp}")
    print(f"Label accuracy among matched spans: {label_accuracy * 100:.2f}%")
    print(f"Precision: {entity_precision * 100:.2f}%")
    print(f"Recall:    {entity_recall * 100:.2f}%")
    print(f"F1 score:  {entity_f1 * 100:.2f}%")

    print("\n--- Label Mismatches ---")
    if label_mismatches:
        for item in label_mismatches:
            print(
                f"Doc {item['document']}: {item['value']!r} | "
                f"Expected: {item['expected']} | "
                f"Predicted: {item['predicted']}"
            )
    else:
        print("None")

    print("\n--- Missed Sensitive Spans ---")
    if missed_spans:
        for item in missed_spans:
            print(
                f"Doc {item['document']}: {item['value']!r} | "
                f"Expected: {item['expected']}"
            )
    else:
        print("None")

    print("\n--- Unexpected Predictions ---")
    if unexpected_spans:
        for item in unexpected_spans:
            print(
                f"Doc {item['document']}: {item['value']!r} | "
                f"Predicted: {item['predicted']}"
            )
    else:
        print("None")

    results = {
        "documents": document_count,
        "expected_entities": expected_total,
        "predicted_entities": predicted_total,
        "span_detection": {
            "true_positives": span_tp,
            "false_positives": span_fp,
            "false_negatives": span_fn,
            "precision": span_precision,
            "recall": span_recall,
            "f1": span_f1,
        },
        "strict_entity_classification": {
            "correct_entities": strict_tp,
            "label_accuracy_on_matched_spans": label_accuracy,
            "precision": entity_precision,
            "recall": entity_recall,
            "f1": entity_f1,
        },
        "label_mismatches": label_mismatches,
        "missed_spans": missed_spans,
        "unexpected_spans": unexpected_spans,
    }

    output_path = BASE_DIR / "data" / "evaluation" / "realistic_eval_results.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print(f"\nResults saved to: {output_path}")
    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()