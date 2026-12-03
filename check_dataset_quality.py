import ast
from datasets import load_dataset

print("Checking exactly 1,000 Nemotron-PII records...")

dataset = load_dataset(
    "nvidia/Nemotron-PII",
    split="train",
    streaming=True
)

total = 0
valid_records = 0
invalid_spans = 0
parse_errors = 0
empty_spans = 0
label_counts = {}

for i, row in enumerate(dataset):
    if i >= 1000:
        break

    total += 1

    try:
        spans = ast.literal_eval(row["spans"])
    except (ValueError, SyntaxError, TypeError):
        parse_errors += 1
        continue

    record_valid = True

    for span in spans:
        start = span.get("start")
        end = span.get("end")
        annotated = span.get("text")
        label = span.get("label")

        if (
            not isinstance(start, int)
            or not isinstance(end, int)
            or start < 0
            or end <= start
            or end > len(row["text"])
            or row["text"][start:end] != annotated
        ):
            invalid_spans += 1
            record_valid = False
            continue

        label_counts[label] = label_counts.get(label, 0) + 1

    if not spans:
        empty_spans += 1

    if record_valid:
        valid_records += 1

print("\n========== QUALITY REPORT ==========")
print("Records checked:", total)
print("Records with valid spans:", valid_records)
print("Invalid spans:", invalid_spans)
print("Parsing errors:", parse_errors)
print("Records with no spans:", empty_spans)

print("\nPII CATEGORY COUNTS:")
for label, count in sorted(label_counts.items()):
    print(label, ":", count)
