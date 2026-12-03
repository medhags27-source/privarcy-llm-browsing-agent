import ast
import json
from pathlib import Path
from collections import Counter
from datasets import load_dataset

OUTPUT = Path("data/processed")
OUTPUT.mkdir(parents=True, exist_ok=True)

def prepare_record(row):
    try:
        spans = ast.literal_eval(row["spans"])
    except (ValueError, SyntaxError, TypeError):
        return None

    if not isinstance(spans, list):
        return None

    entities = []

    for span in spans:
        if not isinstance(span, dict):
            return None

        start = span.get("start")
        end = span.get("end")
        label = span.get("label")
        annotated = span.get("text")

        if (
            not isinstance(start, int)
            or not isinstance(end, int)
            or not isinstance(label, str)
            or start < 0
            or end <= start
            or end > len(row["text"])
        ):
            return None

        actual = row["text"][start:end]

        if not isinstance(annotated, (str, int)):
            return None

        if str(actual).casefold() != str(annotated).casefold():
            return None

        entities.append({
            "start": start,
            "end": end,
            "label": label
        })

    entities.sort(key=lambda x: (x["start"], x["end"]))

    for previous, current in zip(entities, entities[1:]):
        if current["start"] < previous["end"]:
            return None

    return {
        "text": row["text"],
        "entities": entities,
        "domain": row["domain"],
        "document_type": row["document_type"]
    }


def save_records(name, records):
    path = OUTPUT / f"{name}.jsonl"

    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    labels = Counter(
        entity["label"]
        for record in records
        for entity in record["entities"]
    )

    print(f"\n{name.upper()} SAVED")
    print("Records:", len(records))
    print("PII entities:", sum(labels.values()))
    print("PII categories:", len(labels))
    print("File:", path)


print("Preparing training and validation data...")

train_stream = load_dataset(
    "nvidia/Nemotron-PII",
    split="train",
    streaming=True
).shuffle(seed=42, buffer_size=10000)

records = []
for row in train_stream:
    prepared = prepare_record(row)
    if prepared is not None:
        records.append(prepared)

    if len(records) == 9000:
        break

if len(records) < 9000:
    raise RuntimeError("Could not collect 9,000 valid records.")

save_records("train", records[:8000])
save_records("validation", records[8000:9000])

print("\nPreparing official test data...")

test_stream = load_dataset(
    "nvidia/Nemotron-PII",
    split="test",
    streaming=True
)

test_records = []

for row in test_stream:
    prepared = prepare_record(row)
    if prepared is not None:
        test_records.append(prepared)

    if len(test_records) == 2000:
        break

if len(test_records) < 2000:
    raise RuntimeError("Could not collect 2,000 valid test records.")

save_records("test", test_records)

print("\n========== FINAL REPORT ==========")
print("Training:", len(records[:8000]))
print("Validation:", len(records[8000:9000]))
print("Testing:", len(test_records))
print("DATASET PREPARATION COMPLETE!")
