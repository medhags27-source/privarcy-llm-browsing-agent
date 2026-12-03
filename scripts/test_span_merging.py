
from backend.main import merge_overlapping_detections


def run_test(name, detections, expected):
    result = merge_overlapping_detections(detections)

    assert result == expected, (
        f"\n{name} FAILED"
        f"\nExpected: {expected}"
        f"\nReceived: {result}"
    )

    print(f"PASS: {name}")


# Test 1: Partial overlap
run_test(
    "Partial overlap",
    [
        {"type": "PHONE", "start": 10, "end": 20, "source": "regex"},
        {"type": "phone_number", "start": 15, "end": 25, "source": "spacy"},
    ],
    [
        {"type": "PHONE", "start": 10, "end": 25, "source": "regex+spacy"}
    ]
)


# Test 2: Nested spans
run_test(
    "Nested spans",
    [
        {"type": "phone_number", "start": 5, "end": 30, "source": "spacy"},
        {"type": "PHONE", "start": 10, "end": 20, "source": "regex"},
    ],
    [
        {"type": "PHONE", "start": 5, "end": 30, "source": "regex+spacy"}
    ]
)


# Test 3: Same span detected by both
run_test(
    "Identical spans",
    [
        {"type": "EMAIL", "start": 0, "end": 18, "source": "regex"},
        {"type": "email", "start": 0, "end": 18, "source": "spacy"},
    ],
    [
        {"type": "EMAIL", "start": 0, "end": 18, "source": "regex+spacy"}
    ]
)


# Test 4: Separate spans must remain separate
run_test(
    "Separate spans",
    [
        {"type": "EMAIL", "start": 0, "end": 10, "source": "regex"},
        {"type": "PHONE", "start": 15, "end": 25, "source": "regex"},
    ],
    [
        {"type": "EMAIL", "start": 0, "end": 10, "source": "regex"},
        {"type": "PHONE", "start": 15, "end": 25, "source": "regex"},
    ]
)


# Test 5: Chain of overlapping spans
run_test(
    "Chain overlap",
    [
        {"type": "PHONE", "start": 0, "end": 10, "source": "regex"},
        {"type": "phone_number", "start": 8, "end": 18, "source": "spacy"},
        {"type": "phone_number", "start": 16, "end": 25, "source": "spacy"},
    ],
    [
        {"type": "PHONE", "start": 0, "end": 25, "source": "regex+spacy"}
    ]
)


print("\nAll span-merging tests passed!")
