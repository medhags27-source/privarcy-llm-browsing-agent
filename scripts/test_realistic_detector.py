
import json
from pathlib import Path

from backend.main import detect_all_pii

DATASET = Path("data/evaluation/realistic_test.jsonl")

with DATASET.open(encoding="utf-8") as file:
    records = [json.loads(line) for line in file]

for index, record in enumerate(records, start=1):
    text = record["text"]
    expected = record["entities"]
    predicted = detect_all_pii(text)

    print(f"\nTEST {index}")
    print("Expected entities:", len(expected))
    print("Predicted entities:", len(predicted))

    print("EXPECTED:")
    for entity in expected:
        value = text[entity["start"]:entity["end"]]
        print(f"  {entity['label']}: {value}")

    print("PREDICTED:")
    for entity in predicted:
        value = text[entity["start"]:entity["end"]]
        print(f"  {entity['type']}: {value}")

print("\nRealistic detector inspection completed.")
