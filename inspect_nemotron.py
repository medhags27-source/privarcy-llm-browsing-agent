from datasets import get_dataset_config_names

DATASET = "nvidia/Nemotron-PII"

print("Checking NVIDIA Nemotron configurations...")

configs = get_dataset_config_names(DATASET)

print("\nAvailable configurations:")
for config in configs:
    print("-", config)
