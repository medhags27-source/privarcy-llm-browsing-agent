
import json
import sys
from collections import Counter
from pathlib import Path

# Ensure project root is available for imports.
BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from backend.main import nlp, detect_all_pii
from ml.pii_detector.address_guard import apply_guard
from ml.pii_detector.regex_detector import detect_pii


DATASET_PATH = BASE_DIR / "data" / "evaluation" / "realistic_test.jsonl"
OUTPUT_PATH = BASE_DIR / "data" / "evaluation" / "realistic_eval_results.json"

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
        if precision + recall else 0.0
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
    }


def raw_spacy_predictions(text):
    doc = nlp(text)
    return [
        {
            "type": entity.label_,
            "start": entity.start_char,
            "end": entity.end_char,
            "source": "spacy",
        }
        for entity in doc.ents
    ]


def guarded_spacy_predictions(text):
    raw = raw_spacy_predictions(text)
    kept, _rejected = apply_guard(text, raw)
    return kept


def regex_predictions(text):
    return [
        {
            "type": item["type"],
            "start": item["start"],
            "end": item["end"],
            "source": "regex",
        }
        for item in detect_pii(text)
    ]


def hybrid_predictions(text):
    return detect_all_pii(text)


def prediction_counter(predictions):
    return Counter(
        (
            item["start"],
            item["end"],
            normalize_label(item.get("type", item.get("label", "unknown"))),
        )
        for item in predictions
    )


def span_counter(predictions):
    return Counter(
        (item["start"], item["end"])
        for item in predictions
    )


def evaluate_system(records, system_name, predictor):
    expected_total = 0
    predicted_total = 0
    span_tp = 0
    strict_tp = 0

    per_label_counts = {}
    label_mismatches = []
    missed_spans = []
    unexpected_spans = []

    for document_number, record in enumerate(records, start=1):
        text = record["text"]
        expected = record.get("entities", [])
        predicted = predictor(text)

        expected_entities = [
            {
                "start": entity["start"],
                "end": entity["end"],
                "type": normalize_label(entity["label"]),
            }
            for entity in expected
        ]

        predicted_entities = [
            {
                "start": item["start"],
                "end": item["end"],
                "type": normalize_label(
                    item.get("type", item.get("label", "unknown"))
                ),
            }
            for item in predicted
        ]

        expected_strict = prediction_counter(expected_entities)
        predicted_strict = prediction_counter(predicted_entities)

        expected_spans = span_counter(expected_entities)
        predicted_spans = span_counter(predicted_entities)

        matched_spans = expected_spans & predicted_spans
        matched_strict = expected_strict & predicted_strict

        expected_total += sum(expected_strict.values())
        predicted_total += sum(predicted_strict.values())
        span_tp += sum(matched_spans.values())
        strict_tp += sum(matched_strict.values())

        # Per-label strict entity counts.
        labels = {
            item["type"] for item in expected_entities + predicted_entities
        }

        for label in labels:
            expected_label = Counter({
                key: count
                for key, count in expected_strict.items()
                if key[2] == label
            })

            predicted_label = Counter({
                key: count
                for key, count in predicted_strict.items()
                if key[2] == label
            })

            counts = per_label_counts.setdefault(
                label,
                {"tp": 0, "expected": 0, "predicted": 0},
            )

            counts["tp"] += sum(
                (expected_label & predicted_label).values()
            )
            counts["expected"] += sum(expected_label.values())
            counts["predicted"] += sum(predicted_label.values())

        # Report exact-span label mismatches.
        expected_by_span = {
            (item["start"], item["end"]): item["type"]
            for item in expected_entities
        }
        predicted_by_span = {
            (item["start"], item["end"]): item["type"]
            for item in predicted_entities
        }

        for span in expected_by_span.keys() & predicted_by_span.keys():
            expected_label = expected_by_span[span]
            predicted_label = predicted_by_span[span]

            if expected_label != predicted_label:
                label_mismatches.append({
                    "document": document_number,
                    "value": text[span[0]:span[1]],
                    "expected": expected_label,
                    "predicted": predicted_label,
                })

        # Missing and unexpected spans.
        for span, count in (expected_spans - predicted_spans).items():
            missed_spans.append({
                "document": document_number,
                "value": text[span[0]:span[1]],
                "count": count,
            })

        for span, count in (predicted_spans - expected_spans).items():
            unexpected_spans.append({
                "document": document_number,
                "value": text[span[0]:span[1]],
                "count": count,
            })

    span_fp = predicted_total - span_tp
    span_fn = expected_total - span_tp

    strict_fp = predicted_total - strict_tp
    strict_fn = expected_total - strict_tp

    per_label_results = {}

    for label, counts in sorted(per_label_counts.items()):
        tp = counts["tp"]
        fp = counts["predicted"] - tp
        fn = counts["expected"] - tp

        per_label_results[label] = calculate_metrics(tp, fp, fn)

    return {
        "documents": len(records),
        "expected_entities": expected_total,
        "predicted_entities": predicted_total,
        "span_detection": calculate_metrics(
            span_tp, span_fp, span_fn
        ),
        "strict_entity_classification": calculate_metrics(
            strict_tp, strict_fp, strict_fn
        ),
        "per_label": per_label_results,
        "label_mismatches": label_mismatches,
        "missed_spans": missed_spans,
        "unexpected_spans": unexpected_spans,
    }


def load_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {DATASET_PATH}"
        )

    records = []

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {error}"
                ) from error

            if "text" not in record:
                raise ValueError(
                    f"Missing 'text' field on line {line_number}"
                )

            records.append(record)

    if not records:
        raise ValueError("Evaluation dataset is empty.")

    return records


def print_results(results):
    print("\n========== MODEL COMPARISON ==========")
    print(f"Documents evaluated: {results['raw_spacy']['documents']}")

    for system_name, result in results.items():
        span = result["span_detection"]
        strict = result["strict_entity_classification"]

        print(f"\n--- {system_name.upper()} ---")

        print(
            "Span detection: "
            f"P={span['precision'] * 100:.2f}% | "
            f"R={span['recall'] * 100:.2f}% | "
            f"F1={span['f1'] * 100:.2f}%"
        )

        print(
            "Strict entity:  "
            f"P={strict['precision'] * 100:.2f}% | "
            f"R={strict['recall'] * 100:.2f}% | "
            f"F1={strict['f1'] * 100:.2f}%"
        )

        print("\nPer-label strict F1:")

        for label, metrics in result["per_label"].items():
            print(
                f"  {label}: "
                f"P={metrics['precision'] * 100:.2f}% "
                f"R={metrics['recall'] * 100:.2f}% "
                f"F1={metrics['f1'] * 100:.2f}%"
            )

        print(
            f"\nLabel mismatches: {len(result['label_mismatches'])}"
        )
        print(f"Missed spans: {len(result['missed_spans'])}")
        print(f"Unexpected spans: {len(result['unexpected_spans'])}")


def main():
    records = load_dataset()

    systems = {
        "raw_spacy": raw_spacy_predictions,
        "guarded_spacy": guarded_spacy_predictions,
        "regex_only": regex_predictions,
        "hybrid": hybrid_predictions,
    }

    results = {
        name: evaluate_system(records, name, predictor)
        for name, predictor in systems.items()
    }

    print_results(results)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "dataset": str(DATASET_PATH),
                "documents": len(records),
                "results": results,
            },
            file,
            indent=4,
        )

    print(f"\nDetailed results saved to: {OUTPUT_PATH}")
    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
