import json
from pathlib import Path

from backend.main import (
    detect_all_pii,
    redact_pii,
    verify_sanitization,
)


BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = BASE_DIR / "data" / "evaluation" / "realistic_test.jsonl"


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    total_documents = 0
    total_expected_entities = 0
    correctly_redacted = 0
    exposed_entities = []
    verification_failures = []
    redaction_failures = []

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            record = json.loads(line)
            text = record["text"]
            expected_entities = record.get("entities", [])

            total_documents += 1
            total_expected_entities += len(expected_entities)

            try:
                detections = detect_all_pii(text)
                sanitized_text = redact_pii(text, detections)

                # Check every manually annotated sensitive value.
                for entity in expected_entities:
                    value = text[entity["start"]:entity["end"]]

                    if value not in sanitized_text:
                        correctly_redacted += 1
                    else:
                        exposed_entities.append({
                            "document": line_number,
                            "value": value,
                            "label": entity["label"],
                        })

                # Check whether the existing verification function passes.
                verified, remaining_pii = verify_sanitization(
                    sanitized_text
                )

                if not verified:
                    verification_failures.append({
                        "document": line_number,
                        "remaining": remaining_pii,
                    })

                # Ensure the output is a string.
                if not isinstance(sanitized_text, str):
                    redaction_failures.append({
                        "document": line_number,
                        "reason": "Redaction did not return a string",
                    })

            except Exception as error:
                redaction_failures.append({
                    "document": line_number,
                    "reason": str(error),
                })

    print("\n========== REALISTIC REDACTION TEST ==========")
    print(f"Documents tested: {total_documents}")
    print(f"Expected sensitive values: {total_expected_entities}")
    print(f"Successfully removed: {correctly_redacted}")
    print(f"Exposed sensitive values: {len(exposed_entities)}")
    print(f"Verification failures: {len(verification_failures)}")
    print(f"Redaction errors: {len(redaction_failures)}")

    print("\n--- Exposed Sensitive Values ---")
    if exposed_entities:
        for item in exposed_entities:
            print(
                f"Doc {item['document']}: {item['value']!r} "
                f"({item['label']})"
            )
    else:
        print("None")

    print("\n--- Verification Failures ---")
    if verification_failures:
        for item in verification_failures:
            print(f"Doc {item['document']}: {item['remaining']}")
    else:
        print("None")

    print("\n--- Redaction Errors ---")
    if redaction_failures:
        for item in redaction_failures:
            print(f"Doc {item['document']}: {item['reason']}")
    else:
        print("None")

    if (
        correctly_redacted == total_expected_entities
        and not exposed_entities
        and not verification_failures
        and not redaction_failures
    ):
        print("\nRESULT: ALL TESTED VALUES WERE REDACTED.")
    else:
        print("\nRESULT: SOME REDACTION CHECKS FAILED.")


if __name__ == "__main__":
    main()