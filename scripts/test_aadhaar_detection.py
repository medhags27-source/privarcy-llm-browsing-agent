
from ml.pii_detector.regex_detector import detect_pii
from backend.main import detect_all_pii, redact_pii


def test_case(name, condition):
    assert condition, f"FAILED: {name}"
    print(f"PASS: {name}")


# Test 1: Continuous Aadhaar with context
text = "Aadhaar number is 123456789012"
result = detect_pii(text)

test_case(
    "Continuous Aadhaar with context",
    len(result) == 1
    and result[0]["type"] == "AADHAAR"
    and result[0]["value"] == "123456789012"
)


# Test 2: Aadhaar with colon
text = "Aadhaar number: 123456789012"
result = detect_pii(text)

test_case(
    "Aadhaar with colon",
    len(result) == 1
    and result[0]["type"] == "AADHAAR"
)


# Test 3: Spaced Aadhaar without context
text = "1234 5678 9012"
result = detect_pii(text)

test_case(
    "Spaced Aadhaar without context",
    len(result) == 1
    and result[0]["type"] == "AADHAAR"
)


# Test 4: Unrelated continuous reference number
text = "Reference number: 123456789012"
result = detect_pii(text)

test_case(
    "Unrelated reference number is not detected",
    len(result) == 0
)


# Test 5: Integrated hybrid detector
text = "My Aadhaar number is 123456789012"
result = detect_all_pii(text)

test_case(
    "Integrated detector recognises Aadhaar",
    len(result) == 1
    and result[0]["type"] == "AADHAAR"
)


# Test 6: Full text redaction
sanitized = redact_pii(text, result)

test_case(
    "Complete Aadhaar number is redacted",
    sanitized == "My Aadhaar number is [REDACTED:AADHAAR]"
    and "123456789012" not in sanitized
)


print("\nAll Aadhaar regression tests passed!")
