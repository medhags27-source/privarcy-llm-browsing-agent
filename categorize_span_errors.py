import ast
from datasets import load_dataset

dataset = load_dataset(
    "nvidia/Nemotron-PII",
    split="train",
    streaming=True
)

counts = {
    "valid": 0,
    "case_only_mismatch": 0,
    "type_mismatch": 0,
    "other_mismatch": 0,
    "invalid_offsets": 0
}

examples = {key: [] for key in counts}

for i, row in enumerate(dataset):
    if i >= 1000:
        break

    spans = ast.literal_eval(row["spans"])

    for span in spans:
        start = span.get("start")
        end = span.get("end")
        annotated = span.get("text")

        if not isinstance(start, int) or not isinstance(end, int):
            category = "invalid_offsets"
        elif start < 0 or end <= start or end > len(row["text"]):
            category = "invalid_offsets"
        else:
            actual = row["text"][start:end]

            if actual == annotated:
                category = "valid"
            elif isinstance(annotated, str) and isinstance(actual, str) and actual.casefold() == annotated.casefold():
                category = "case_only_mismatch"
            elif str(actual) == str(annotated):
                category = "type_mismatch"
            else:
                category = "other_mismatch"

        counts[category] += 1

        if category != "valid" and len(examples[category]) < 3:
            examples[category].append({
                "record": i,
                "label": span.get("label"),
                "annotated": repr(annotated),
                "actual": repr(row["text"][start:end])
                    if isinstance(start, int) and isinstance(end, int)
                    and 0 <= start <= end <= len(row["text"])
                    else "INVALID"
            })

print("\n========== MISMATCH REPORT ==========")
for category, count in counts.items():
    print(category, ":", count)

print("\n========== EXAMPLES ==========")
for category, items in examples.items():
    if items:
        print("\n", category)
        for item in items:
            print(item)

