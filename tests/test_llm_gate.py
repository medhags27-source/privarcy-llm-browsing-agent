
import pytest
from fastapi import HTTPException

from backend import main


def test_warn_page_content_prevents_llm_call(monkeypatch):
    llm_calls = []

    def fake_detector(text):
        return [
            {
                "type": "city",
                "start": 0,
                "end": 9,
                "source": "spacy",
            }
        ]

    monkeypatch.setattr(main, "detect_all_pii", fake_detector)
    monkeypatch.setattr(
        main,
        "ask_ollama",
        lambda **kwargs: llm_calls.append(kwargs)
    )

    request = main.AskRequest(
        content="Bengaluru",
        question="Summarize this page"
    )

    with pytest.raises(HTTPException) as exc:
        main.ask_page(request)

    assert exc.value.status_code == 422
    assert llm_calls == []


def test_warn_question_prevents_llm_call(monkeypatch):
    # Masked WARN values in the user's question are replaced with [REDACTED:...]
    # before reaching Ollama; residual unmasked WARN still blocks with HTTP 422.
    llm_calls = []

    def maskable_detector(text):
        if text == "I live in Bengaluru":
            return [{"type": "city", "start": 10, "end": 19, "source": "spacy"}]
        return []

    monkeypatch.setattr(main, "detect_all_pii", maskable_detector)
    monkeypatch.setattr(main, "ask_ollama", lambda **kwargs: llm_calls.append(kwargs) or "Masked OK")

    request = main.AskRequest(
        content="This page contains general information.",
        question="I live in Bengaluru",
    )
    ok_res = main.ask_page(request)
    assert ok_res["verified"] is True
    assert "Bengaluru" not in llm_calls[0]["question"]
    assert "[REDACTED:city]" in llm_calls[0]["question"]

    # If a WARN entity remains detectable on verification, block fail-closed and never call LLM.
    llm_calls.clear()
    monkeypatch.setattr(
        main,
        "detect_all_pii",
        lambda text: [{"type": "city", "start": 10, "end": 19, "source": "spacy"}],
    )
    with pytest.raises(HTTPException) as exc:
        main.ask_page(request)
    assert exc.value.status_code == 422
    assert llm_calls == []


def test_only_sanitized_content_reaches_llm(monkeypatch):
    captured_calls = []

    raw_content = "Contact me at test@example.com"

    def fake_detector(text):
        if text == raw_content:
            return [
                {
                    "type": "email",
                    "start": 14,
                    "end": 30,
                    "source": "regex",
                }
            ]

        return []

    def fake_ollama(**kwargs):
        captured_calls.append(kwargs)
        return "Mock answer"

    monkeypatch.setattr(main, "detect_all_pii", fake_detector)
    monkeypatch.setattr(main, "ask_ollama", fake_ollama)

    request = main.AskRequest(
        content=raw_content,
        question="Summarize this page"
    )

    result = main.ask_page(request)

    assert result["verified"] is True
    assert len(captured_calls) == 1

    sent_content = captured_calls[0]["sanitized_page_content"]

    assert "test@example.com" not in sent_content
    assert "[REDACTED:email]" in sent_content

    assert captured_calls[0]["question"] == "Summarize this page"


def test_verification_failure_prevents_llm_call(monkeypatch):
    llm_calls = []
    calls = {"count": 0}

    def fake_detector(text):
        calls["count"] += 1

        # Initial detection of the webpage.
        if calls["count"] == 1:
            return [
                {
                    "type": "email",
                    "start": 14,
                    "end": 30,
                    "source": "regex",
                }
            ]

        # Simulate residual PII during verification.
        if calls["count"] == 2:
            return [
                {
                    "type": "phone_number",
                    "start": 0,
                    "end": 10,
                    "source": "spacy",
                }
            ]

        return []

    monkeypatch.setattr(main, "detect_all_pii", fake_detector)
    monkeypatch.setattr(
        main,
        "ask_ollama",
        lambda **kwargs: llm_calls.append(kwargs)
    )

    request = main.AskRequest(
        content="Contact me at test@example.com",
        question="Summarize this page"
    )

    with pytest.raises(HTTPException) as exc:
        main.ask_page(request)

    assert exc.value.status_code == 422
    assert llm_calls == []
    assert calls["count"] == 2


def test_detector_failure_prevents_llm_call(monkeypatch):
    llm_calls = []

    def failing_detector(text):
        raise RuntimeError("Simulated detector failure")

    monkeypatch.setattr(main, "detect_all_pii", failing_detector)
    monkeypatch.setattr(
        main,
        "ask_ollama",
        lambda **kwargs: llm_calls.append(kwargs)
    )

    request = main.AskRequest(
        content="Some webpage content",
        question="Summarize this page"
    )

    with pytest.raises(HTTPException) as exc:
        main.ask_page(request)

    assert exc.value.status_code == 500
    assert llm_calls == []
