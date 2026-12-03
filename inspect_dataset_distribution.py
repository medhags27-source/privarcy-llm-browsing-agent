from collections import Counter
from datasets import load_dataset

dataset = load_dataset(
    "nvidia/Nemotron-PII",
    split="train",
    streaming=True
)

seen = set()
duplicates = 0
document_types = Counter()
domains = Counter()
total = 0

for row in dataset:
    if total >= 1000:
        break

    total += 1
    text = row["text"].strip()

    if text in seen:
        duplicates += 1
    else:
        seen.add(text)

    document_types[row["document_type"]] += 1
    domains[row["domain"]] += 1

print("\n========== DATASET SUMMARY ==========")
print("Records checked:", total)
print("Unique texts:", len(seen))
print("Duplicate texts:", duplicates)

print("\n========== DOCUMENT TYPES ==========")
for name, count in document_types.most_common():
    print(name, ":", count)

print("\n========== DOMAINS ==========")
for name, count in domains.most_common():
    print(name, ":", count)
