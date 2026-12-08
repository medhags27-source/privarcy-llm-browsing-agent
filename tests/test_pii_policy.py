
import pytest

from backend.pii_policy import (
    PII_POLICY,
    REDACT,
    WARN,
    IGNORE,
    get_pii_action,
    is_redaction_required,
    requires_review,
)

from backend.main import (
    merge_overlapping_detections,
    redact_pii,
)


# --------------------------------------------------
# POLICY TESTS
# --------------------------------------------------

def test_policy_contains_54_labels():
    assert len(PII_POLICY) == 54


def test_policy_action_counts():
    assert list(PII_POLICY.values()).count(REDACT) == 39
    assert list(PII_POLICY.values()).count(WARN) == 14
    assert list(PII_POLICY.values()).count(IGNORE) == 1


def test_unknown_label_defaults_to_redact():
    assert get_pii_action("unknown_label") == REDACT


def test_uppercase_labels_are_supported():
    assert get_pii_action("EMAIL") == REDACT


def test_language_is_ignored():
    assert get_pii_action("language") == IGNORE


def test_city_requires_review():
    assert requires_review("city")


def test_email_requires_redaction():
    assert is_redaction_required("email")


# --------------------------------------------------
# OVERLAPPING DETECTION TESTS
# --------------------------------------------------

def test_warn_wins_over_ignore():
    detections = [
        {"type": "language", "start": 0, "end": 10, "source": "spacy"},
        {"type": "city", "start": 5, "end": 15, "source": "regex"},
    ]

    result = merge_overlapping_detections(detections)

    assert len(result) == 1
    assert result[0]["type"] == "city"
    assert result[0]["start"] == 0
    assert result[0]["end"] == 15


def test_redact_wins_over_ignore():
    detections = [
        {"type": "language", "start": 0, "end": 10, "source": "spacy"},
        {"type": "email", "start": 5, "end": 15, "source": "regex"},
    ]

    result = merge_overlapping_detections(detections)

    assert len(result) == 1
    assert result[0]["type"] == "email"


def test_warn_wins_over_redact():
    detections = [
        {"type": "email", "start": 0, "end": 15, "source": "regex"},
        {"type": "city", "start": 5, "end": 20, "source": "spacy"},
    ]

    result = merge_overlapping_detections(detections)

    assert len(result) == 1
    assert result[0]["type"] == "city"
    assert result[0]["start"] == 0
    assert result[0]["end"] == 20


def test_empty_detections_return_empty_list():
    assert merge_overlapping_detections([]) == []


# --------------------------------------------------
# REDACTION TESTS
# --------------------------------------------------

def test_email_is_redacted():
    text = "Contact me at test@example.com"

    detections = [
        {
            "type": "email",
            "start": 14,
            "end": 30,
            "source": "regex",
        }
    ]

    result = redact_pii(text, detections)

    assert "test@example.com" not in result
    assert "[REDACTED:email]" in result


def test_ignored_language_is_preserved():
    text = "I speak English"

    detections = [
        {
            "type": "language",
            "start": 8,
            "end": 15,
            "source": "spacy",
        }
    ]

    result = redact_pii(text, detections)

    assert result == text


def test_unknown_label_is_redacted():
    text = "Secret information"

    detections = [
        {
            "type": "unexpected_label",
            "start": 0,
            "end": 6,
            "source": "spacy",
        }
    ]

    result = redact_pii(text, detections)

    assert result == "[REDACTED:unexpected_label] information"
