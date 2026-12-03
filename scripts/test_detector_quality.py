
from backend.main import detect_all_pii

test_cases = [
    (
        "Person names",
        "My name is Alice Johnson and my manager is Robert Smith."
    ),
    (
        "Email",
        "Contact me at alice.johnson@example.com."
    ),
    (
        "Phone",
        "My phone number is +91 9876543210."
    ),
    (
        "Address",
        "I live at 24 MG Road, Bengaluru, Karnataka 560001."
    ),
    (
        "Date of birth",
        "My date of birth is 15 August 2005."
    ),
    (
        "Credit card",
        "My card number is 4532 1488 0343 6467."
    ),
    (
        "Identification number",
        "My identification number is 123456789012."
    ),
    (
        "Ordinary text - negative control",
        "Artificial intelligence helps computers process information."
    ),
]


for category, text in test_cases:
    detections = detect_all_pii(text)

    print("\n" + "=" * 60)
    print(f"TEST: {category}")
    print(f"INPUT: {text}")

    if detections:
        print("DETECTIONS:")

        for item in detections:
            detected_text = text[item["start"]:item["end"]]

            print(
                f"  Type: {item['type']} | "
                f"Text: {detected_text} | "
                f"Source: {item['source']}"
            )
    else:
        print("DETECTIONS: None")

    print(f"TOTAL: {len(detections)}")


print("\nDetector quality inspection completed.")
