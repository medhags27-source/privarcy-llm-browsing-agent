
import json
from pathlib import Path

import spacy
from spacy.tokens import DocBin
from spacy.scorer import Scorer
from spacy.training import Example


BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "models" / "pii_ner" / "model-best"
TEST_PATH = BASE_DIR / "data" / "processed" / "spacy" / "test.spacy"

OUTPUT_PATH = (
    BASE_DIR / "ml" / "evaluation" / "model_evaluation_results.json"
)


def evaluate_model():
    print("Loading trained model...")
    nlp = spacy.load(MODEL_PATH)

    print("Loading test dataset...")
    docbin = DocBin().from_disk(TEST_PATH)
    gold_docs = list(docbin.get_docs(nlp.vocab))

    examples = []

    print(f"Evaluating {len(gold_docs)} documents...")

    for gold_doc in gold_docs:
        predicted_doc = nlp(gold_doc.text)
        examples.append(Example(predicted_doc, gold_doc))

    scores = Scorer().score(examples)

    overall = {
        "precision": scores["ents_p"] * 100,
        "recall": scores["ents_r"] * 100,
        "f1": scores["ents_f"] * 100,
    }

    per_category = {}

    for label, metrics in scores["ents_per_type"].items():
        per_category[label] = {
            "precision": metrics["p"] * 100,
            "recall": metrics["r"] * 100,
            "f1": metrics["f"] * 100,
        }

    results = {
        "documents_evaluated": len(gold_docs),
        "overall": overall,
        "per_category": per_category,
    }

    print("\n========== OVERALL RESULTS ==========")
    print(f"Documents: {len(gold_docs)}")
    print(f"Precision: {overall['precision']:.2f}%")
    print(f"Recall:    {overall['recall']:.2f}%")
    print(f"F1-score:  {overall['f1']:.2f}%")

    print("\n========== PER-CATEGORY RESULTS ==========")

    for label, metrics in sorted(per_category.items()):
        print(
            f"{label:35}"
            f"P: {metrics['precision']:6.2f}%  "
            f"R: {metrics['recall']:6.2f}%  "
            f"F1: {metrics['f1']:6.2f}%"
        )

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    evaluate_model()
