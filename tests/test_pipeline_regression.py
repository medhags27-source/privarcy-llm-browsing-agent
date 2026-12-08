import pytest
from fastapi.testclient import TestClient

from backend import main
from backend.pii_policy import REDACT, get_pii_action


client = TestClient(main.app)


def test_email_input_is_captured_and_redacted_lowercase():
    payload = {
        "content": (
            "Sign in\n\n--- Visible Form Fields ---\n"
            "Email: test@example.com\n"
            "Work Email: abc@gmail.com"
        )
    }
    response = client.post("/api/capture", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["verified"] is True
    assert "test@example.com" not in data["sanitized_content"]
    assert "abc@gmail.com" not in data["sanitized_content"]
    assert data["sanitized_content"].count("[REDACTED:email]") == 2


def test_first_and_last_name_are_redacted():
    payload = {
        "content": (
            "Profile\n\n--- Visible Form Fields ---\n"
            "First Name: Aarav\n"
            "Last Name: Sharma"
        )
    }
    response = client.post("/api/capture", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["verified"] is True
    assert "Aarav" not in data["sanitized_content"]
    assert "Sharma" not in data["sanitized_content"]
    assert "[REDACTED:first_name]" in data["sanitized_content"]
    assert "[REDACTED:last_name]" in data["sanitized_content"]


def test_phone_and_street_address_are_protected():
    payload = {
        "content": (
            "Delivery Details\n\n--- Visible Form Fields ---\n"
            "Phone Number: +91 9876543210\n"
            "Street Address: 221B Baker Street"
        )
    }
    response = client.post("/api/capture", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["verified"] is True
    assert "9876543210" not in data["sanitized_content"]
    assert "221B Baker Street" not in data["sanitized_content"]
    assert "[REDACTED:phone_number]" in data["sanitized_content"]
    assert "[REDACTED:street_address]" in data["sanitized_content"]


def test_card_number_in_text_is_redacted():
    payload = {
        "content": "Payment card number is 4532 1488 0343 6467."
    }
    response = client.post("/api/capture", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["verified"] is True
    assert "4532 1488 0343 6467" not in data["sanitized_content"]
    assert "[REDACTED:credit_debit_card]" in data["sanitized_content"]


def test_local_secret_placeholders_survive_capture_and_verification():
    payload = {
        "content": (
            "Login Form\n\n--- Visible Form Fields ---\n"
            "Email: test@example.com\n"
            "Password: [REDACTED:password]\n"
            "One-Time Code: [REDACTED:otp]\n"
            "Security Code: [REDACTED:cvv]\n"
            "Card Number: [REDACTED:credit_debit_card]"
        )
    }
    response = client.post("/api/capture", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["verified"] is True
    sanitized = data["sanitized_content"]
    assert "test@example.com" not in sanitized
    assert "[REDACTED:email]" in sanitized
    assert "[REDACTED:password]" in sanitized
    assert "[REDACTED:otp]" in sanitized
    assert "[REDACTED:cvv]" in sanitized
    assert "[REDACTED:credit_debit_card]" in sanitized


def test_java_programming_context_not_flagged_as_city():
    text = (
        "QA Practice Hub\n"
        "Learn Java, Python, and Selenium automation testing.\n"
        "← Back\n"
        "Email: test@example.com"
    )
    detections = main.detect_all_pii(text)
    labels = {item["type"].lower() for item in detections}
    assert "city" not in labels
    assert "company_name" not in labels
    assert "email" in labels

    response = client.post("/api/capture", json={"content": text})
    assert response.status_code == 200
    data = response.json()
    assert data["verified"] is True
    assert "[REDACTED:email]" in data["sanitized_content"]


def test_genuine_city_in_address_still_protected_and_blocks():
    text = "Shipping address:\nStreet: 12 Main Road\nCity: Java"
    response = client.post("/api/capture", json={"content": text})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "city" in detail["warning_categories"]

    text_bengaluru = "Address: 24 MG Road, Bengaluru, Karnataka 560001"
    response_blr = client.post("/api/capture", json={"content": text_bengaluru})
    assert response_blr.status_code == 422
    assert "city" in response_blr.json()["detail"]["warning_categories"]


def test_navigation_back_filtered_but_genuine_company_not_ignored(monkeypatch):
    nav_detection = {
        "type": "company_name",
        "start": 0,
        "end": 6,
        "source": "spacy",
    }
    assert main.is_navigation_false_positive("← Back", nav_detection) is True

    genuine_company_text = "Acme Corporation"
    company_detection = {
        "type": "company_name",
        "start": 0,
        "end": len(genuine_company_text),
        "source": "spacy",
    }
    assert (
        main.is_navigation_false_positive(genuine_company_text, company_detection)
        is False
    )

    # Confirm a genuine company_name detection still triggers WARN 422.
    monkeypatch.setattr(
        main,
        "detect_all_pii",
        lambda text: [company_detection],
    )
    response = client.post("/api/capture", json={"content": genuine_company_text})
    assert response.status_code == 422
    assert "company_name" in response.json()["detail"]["warning_categories"]


def test_degenerate_spacy_false_positives_filtered_safely():
    sample = "File size: 25 KB\nPayment method: Mastercard\nSymbol: ،"
    response = client.post("/api/capture", json={"content": sample})
    assert response.status_code == 200
    assert response.json()["verified"] is True


def test_unknown_pii_label_defaults_to_redact():
    assert get_pii_action("custom_unseen_identifier") == REDACT
    redacted = main.redact_pii(
        "Token: XYZ987",
        [{"type": "custom_unseen_identifier", "start": 7, "end": 13, "source": "spacy"}],
    )
    assert redacted == "Token: [REDACTED:custom_unseen_identifier]"


def test_warn_and_verification_failure_block_ask_endpoint(monkeypatch):
    llm_calls = []
    monkeypatch.setattr(main, "ask_ollama", lambda **kw: llm_calls.append(kw))

    # WARN blocks /api/ask
    response_warn = client.post(
        "/api/ask",
        json={"content": "City: Java", "question": "What city is listed?"},
    )
    assert response_warn.status_code == 422
    assert llm_calls == []

    # Verification failure blocks /api/ask
    calls = {"n": 0}

    def fail_on_verify(text):
        calls["n"] += 1
        if calls["n"] == 1:
            return [{"type": "email", "start": 7, "end": 23, "source": "regex"}]
        return [{"type": "phone_number", "start": 0, "end": 10, "source": "regex"}]

    monkeypatch.setattr(main, "detect_all_pii", fail_on_verify)
    response_verify_fail = client.post(
        "/api/ask",
        json={"content": "Email: test@example.com", "question": "Summarize"},
    )
    assert response_verify_fail.status_code == 422
    assert llm_calls == []


def test_ask_endpoint_sends_only_sanitized_content_and_question(monkeypatch):
    sent_to_ollama = []

    def fake_ollama(*, question, sanitized_page_content):
        sent_to_ollama.append(
            {
                "question": question,
                "sanitized_page_content": sanitized_page_content,
            }
        )
        return "Synthetic summary response."

    monkeypatch.setattr(main, "ask_ollama", fake_ollama)

    response = client.post(
        "/api/ask",
        json={
            "content": (
                "Checkout\n--- Visible Form Fields ---\n"
                "Email: test@example.com\n"
                "Password: [REDACTED:password]\n"
                "CVV: [REDACTED:cvv]"
            ),
            "question": "Did abc@gmail.com submit a password?",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["verified"] is True
    assert data["answer"] == "Synthetic summary response."
    assert data["content_detections"] >= 1
    assert data["question_detections"] >= 1

    assert len(sent_to_ollama) == 1
    outbound = sent_to_ollama[0]
    assert "test@example.com" not in outbound["sanitized_page_content"]
    assert "[REDACTED:email]" in outbound["sanitized_page_content"]
    assert "[REDACTED:password]" in outbound["sanitized_page_content"]
    assert "[REDACTED:cvv]" in outbound["sanitized_page_content"]
    assert "abc@gmail.com" not in outbound["question"]
    assert "[REDACTED:email]" in outbound["question"]
