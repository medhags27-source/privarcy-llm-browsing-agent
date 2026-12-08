
import backend.llm_client as llm_client


class FakeResponse:
    def raise_for_status(self):
        pass

    def json(self):
        return {
            "message": {
                "content": "The webpage contains contact information."
            }
        }


def test_only_sanitized_content_is_sent_to_ollama(monkeypatch):
    captured = {}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["payload"] = json
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(llm_client.requests, "post", fake_post)

    answer = llm_client.ask_ollama(
        question="What contact information is shown?",
        sanitized_page_content=(
            "Contact: [REDACTED:email]"
        )
    )

    sent_payload = captured["payload"]

    assert captured["url"] == llm_client.OLLAMA_URL
    assert captured["timeout"] == (5, 120)
    assert sent_payload["model"] == "qwen3:4b"

    message_text = " ".join(
        message["content"] for message in sent_payload["messages"]
    )

    assert "[REDACTED:email]" in message_text
    assert "person@example.com" not in message_text
    assert answer == "The webpage contains contact information."


def test_ollama_request_uses_local_endpoint(monkeypatch):
    captured = {}

    def fake_post(url, json, timeout):
        captured["url"] = url
        return FakeResponse()

    monkeypatch.setattr(llm_client.requests, "post", fake_post)

    llm_client.ask_ollama(
        question="Summarize this page.",
        sanitized_page_content="This is a public webpage."
    )

    assert captured["url"].startswith("http://127.0.0.1:")


def test_ollama_request_failure_returns_error(monkeypatch):
    import requests
    import pytest

    def fake_post(url, json, timeout):
        raise requests.ConnectionError("Connection failed")

    monkeypatch.setattr(llm_client.requests, "post", fake_post)

    with pytest.raises(RuntimeError, match="Local LLM request failed"):
        llm_client.ask_ollama(
            question="Summarize this page.",
            sanitized_page_content="This is safe content."
        )
