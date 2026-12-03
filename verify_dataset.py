import json
from pathlib import Path

folder = Path("data/processed")

for name in ["train", "validation", "test"]:
    path = folder / f"{name}.jsonl"

    with path.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file]

    print(f"{name.upper()}: {len(records)} records")
    print("First record has text:", bool(records[0]["text"]))
    print("First record PII entities:", len(records[0]["entities"]))
    print()

print("DATASET VERIFICATION COMPLETE!")
