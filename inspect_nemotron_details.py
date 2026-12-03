from datasets import load_dataset_builder

DATASET = "nvidia/Nemotron-PII"

print("Loading dataset metadata...")

builder = load_dataset_builder(DATASET, name="default")

print("\n========== DATASET FEATURES ==========")
print(builder.info.features)

print("\n========== AVAILABLE SPLITS ==========")
for split, info in builder.info.splits.items():
    print(f"{split}: {info.num_examples:,} records")

print("\n========== DATASET DESCRIPTION ==========")
print(builder.info.description[:2000] if builder.info.description else "No description available")
