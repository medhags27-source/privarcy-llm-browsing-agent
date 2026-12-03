from datasets import load_dataset

print("Loading 3 sample records...")

dataset = load_dataset(
    "nvidia/Nemotron-PII",
    split="train",
    streaming=True
)

for i, row in enumerate(dataset):
    print(f"\n========== SAMPLE {i + 1} ==========")
    print("DOMAIN:", row["domain"])
    print("DOCUMENT TYPE:", row["document_type"])
    print("LOCALE:", row["locale"])
    print("TEXT:", row["text"][:700])
    print("SPANS:", row["spans"][:1500])
    print("TAGGED TEXT:", row["text_tagged"][:700])

    if i == 2:
        break
