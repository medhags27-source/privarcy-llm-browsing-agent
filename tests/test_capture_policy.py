
import pytest

from fastapi import HTTPException

from backend import main


def test_warn_detection_blocks_capture(monkeypatch):
    """WARN-level PII must block the request."""

    monkeypatch.setattr(
        main,
        "detect_all_pii",
        lambda text: [
            {
                "type": "city",
                "start": 10,
                "end": 19,
                "source": "spacy",
            }
        ],
    )

    request = main.PageRequest(content="I live in Bengaluru")

    with pytest.raises(HTTPException) as exc:
        main.capture_page(request)

    assert exc.value.status_code == 422
    assert "warning_categories" in exc.value.detail


def test_detector_failure_blocks_capture(monkeypatch):
    """A detector exception must never allow content through."""

    def failing_detector(text):
        raise RuntimeError("Simulated detector failure")

    monkeypatch.setattr(
        main,
        "detect_all_pii",
        failing_detector,
    )

    request = main.PageRequest(content="Some webpage content")

    with pytest.raises(HTTPException) as exc:
        main.capture_page(request)

    assert exc.value.status_code == 500
    assert exc.value.detail == (
        "PII processing failed. Content was blocked."
    )


def test_successful_redaction_requires_verification(monkeypatch):
    """Sanitized content must be verified before being returned."""

    calls = {"count": 0}

    def controlled_detector(text):
        calls["count"] += 1

        if calls["count"] == 1:
            return [
                {
                    "type": "email",
                    "start": 14,
                    "end": 30,
                    "source": "regex",
                }
            ]

        # Second call occurs during verification.
        return []

    monkeypatch.setattr(
        main,
        "detect_all_pii",
        controlled_detector,
    )

    request = main.PageRequest(
        content="Contact me at test@example.com"
    )

    result = main.capture_page(request)

    assert result["status"] == "success"
    assert result["verified"] is True
    assert "test@example.com" not in result["sanitized_content"]
    assert "[REDACTED:email]" in result["sanitized_content"]

    # One call for detection, one for verification.
    assert calls["count"] == 2


def test_verification_failure_blocks_capture(monkeypatch):
    """Residual PII after redaction must block the request."""

    calls = {"count": 0}

    def controlled_detector(text):
        calls["count"] += 1

        if calls["count"] == 1:
            return [
                {
                    "type": "email",
                    "start": 14,
                    "end": 30,
                    "source": "regex",
                }
            ]

        # Simulate PII still being detected after redaction.
        return [
            {
                "type": "phone_number",
                "start": 0,
                "end": 10,
                "source": "spacy",
            }
        ]

    monkeypatch.setattr(
        main,
        "detect_all_pii",
        controlled_detector,
    )

    request = main.PageRequest(
        content="Contact me at test@example.com"
    )

    with pytest.raises(HTTPException) as exc:
        main.capture_page(request)

    assert exc.value.status_code == 422
    assert "remaining_categories" in exc.value.detail
