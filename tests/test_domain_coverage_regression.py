"""Comprehensive regression tests across Personal, Financial, Aadhaar, Name-Exclusion, and LLM Gate."""

import pytest
from fastapi.testclient import TestClient

from backend import main
from backend.pii_policy import REDACT, WARN, get_pii_action

client = TestClient(main.app)


# ---------------------------------------------------------------------------
# PART 4 — PERSONAL INFORMATION & NAME EXCLUSION
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,secret,expected_label",
    [
        ("Email: aarav.test@example.com", "aarav.test@example.com", "email"),
        ("Phone: 9876543210", "9876543210", "phone_number"),
        ("Phone: +91 98765 43210", "+91 98765 43210", "phone_number"),
        ("Phone: +91-98765-43210", "+91-98765-43210", "phone_number"),
        ("Phone: +91 90000 00000", "+91 90000 00000", "phone_number"),
        ("International: +44 20 7946 0958", "+44 20 7946 0958", "phone_number"),
        ("International: +1-415-555-2671", "+1-415-555-2671", "phone_number"),
        ("Date of Birth: 15/08/2001", "15/08/2001", "date_of_birth"),
        ("Date of Birth: 1995-04-12", "1995-04-12", "date_of_birth"),
        ("DOB: 01/01/1990", "01/01/1990", "date_of_birth"),
    ],
)
def test_personal_information_complete_span_detection_and_redaction(text, secret, expected_label):
    resp = client.post("/api/capture", json={"content": text})
    assert resp.status_code == 200
    body = resp.json()
    assert body["verified"] is True

    matched = [d for d in body["detections"] if d["type"] == expected_label]
    assert matched, (text, body["detections"])
    assert any(text[d["start"]:d["end"]] == secret for d in matched), (text, matched)
    assert get_pii_action(expected_label) == REDACT
    assert secret not in body["sanitized_content"]
    assert f"[REDACTED:{expected_label}]" in body["sanitized_content"]


def test_arbitrary_numbers_not_detected_as_phone_number():
    safe_text = "Order Total: 123456\nReference: 20240001\nCode: 1234567890"
    dets = main.detect_all_pii(safe_text)
    assert not any(d["type"] == "phone_number" for d in dets), dets


def test_name_categories_excluded_in_webpage_text_scope_without_blocking_verification(monkeypatch):
    page_text = (
        "Customer Name: Ananya Rao\n"
        "First Name: Aarav\n"
        "Last Name: Sharma\n"
        "Full Name: Meera Nair\n"
        "Email: ananya.rao@example.com\n"
        "Phone: +91 98765 43210"
    )
    cap_resp = client.post("/api/capture", json={"content": page_text})
    assert cap_resp.status_code == 200
    cap_data = cap_resp.json()
    assert cap_data["verified"] is True

    types = {d["type"] for d in cap_data["detections"]}
    assert not types.intersection({"first_name", "last_name", "full_name", "person_name"})
    assert {"email", "phone_number"}.issubset(types)

    sanitized = cap_data["sanitized_content"]
    for excluded_name in ("Ananya Rao", "Aarav", "Sharma", "Meera Nair"):
        assert excluded_name in sanitized
    assert "ananya.rao@example.com" not in sanitized
    assert "+91 98765 43210" not in sanitized

    sent = []
    monkeypatch.setattr(main, "ask_ollama", lambda **kw: sent.append(kw) or "OK")
    ask_resp = client.post(
        "/api/ask",
        json={"content": page_text, "question": "Confirm contact channels.", "source_type": "webpage"},
    )
    assert ask_resp.status_code == 200
    assert len(sent) == 1
    assert "ananya.rao@example.com" not in sent[0]["sanitized_page_content"]
    assert "+91 98765 43210" not in sent[0]["sanitized_page_content"]


# ---------------------------------------------------------------------------
# PART 5 — FINANCIAL INFORMATION (CARDS, CVV, EXPIRY)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,card_span",
    [
        ("Card Number: 4111111111111111", "4111111111111111"),
        ("4111111111111111", "4111111111111111"),
        ("Card Number: 4111 1111 1111 1111", "4111 1111 1111 1111"),
        ("4111 1111 1111 1111", "4111 1111 1111 1111"),
        ("4111-1111-1111-1111", "4111-1111-1111-1111"),
        ("4111 l111 l111 1111", "4111 l111 l111 1111"),
        ("Card Number: 4111 l111 l111 1111", "4111 l111 l111 1111"),
    ],
)
def test_credit_debit_card_formats_and_ocr_confusion_validation(text, card_span):
    resp = client.post("/api/capture", json={"content": text})
    assert resp.status_code == 200
    body = resp.json()
    assert body["verified"] is True
    assert any(
        d["type"] == "credit_debit_card" and text[d["start"]:d["end"]] == card_span
        for d in body["detections"]
    ), body["detections"]
    assert card_span not in body["sanitized_content"]
    assert "[REDACTED:credit_debit_card]" in body["sanitized_content"]


def test_invalid_ocr_letter_sequences_not_converted_to_card():
    non_card_text = (
        "Invalid Luhn OCR string: 4111 l111 l111 1112\n"
        "Four short words: bill list tool cool"
    )
    dets = main.detect_all_pii(non_card_text)
    assert not any(d["type"] == "credit_debit_card" for d in dets), dets


@pytest.mark.parametrize(
    "text,secret",
    [
        ("CVV: 739", "739"),
        ("Security Code: 482", "482"),
        ("Card Verification Value: 621", "621"),
    ],
)
def test_labelled_cvv_detection_and_redaction(text, secret):
    resp = client.post("/api/capture", json={"content": text})
    assert resp.status_code == 200
    body = resp.json()
    assert body["verified"] is True
    assert any(
        d["type"] == "cvv" and text[d["start"]:d["end"]] == secret
        for d in body["detections"]
    ), body["detections"]
    assert get_pii_action("cvv") == REDACT
    assert secret not in body["sanitized_content"]
    assert "[REDACTED:cvv]" in body["sanitized_content"]


def test_unrelated_three_digit_numbers_not_classified_as_cvv():
    for text in (
        "739",
        "Order total is 739 and item code 482",
        "Room 739 and Batch 482",
        "Enter your 3-digit security code on the back",
    ):
        dets = main.detect_all_pii(text)
        assert not any(d["type"] == "cvv" for d in dets), (text, dets)


@pytest.mark.parametrize(
    "text,secret",
    [
        ("Expiry Date: 12/30", "12/30"),
        ("Expiration: 08/28", "08/28"),
        ("Valid Thru: 05/29", "05/29"),
    ],
)
def test_labelled_card_expiry_redacted_while_ordinary_date_stays_warn(text, secret):
    resp = client.post("/api/capture", json={"content": text})
    assert resp.status_code == 200
    body = resp.json()
    assert body["verified"] is True
    assert get_pii_action("card_expiry") == REDACT
    assert any(
        d["type"] == "card_expiry" and text[d["start"]:d["end"]] == secret
        for d in body["detections"]
    ), body["detections"]
    assert secret not in body["sanitized_content"]
    assert "[REDACTED:card_expiry]" in body["sanitized_content"]

    normal_date = "Meeting scheduled on 12/30"
    date_dets = main.detect_all_pii(normal_date)
    assert any(d["type"] == "date" and get_pii_action(d["type"]) == WARN for d in date_dets), date_dets
    assert not any(d["type"] == "card_expiry" for d in date_dets), date_dets


# ---------------------------------------------------------------------------
# PART 6 — AADHAAR DETECTION & POLICY
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,aadhaar_val",
    [
        ("999988887777", "999988887777"),
        ("9999 8888 7777", "9999 8888 7777"),
        ("9999-8888-7777", "9999-8888-7777"),
        ("Aadhaar Number: 999988887777", "999988887777"),
        ("Aadhaar Number: 9999 8888 7777", "9999 8888 7777"),
        ("Aadhaar Number: 9999-8888-7777", "9999-8888-7777"),
    ],
)
def test_aadhaar_formats_complete_span_without_postcode_misclassification(text, aadhaar_val):
    resp = client.post("/api/capture", json={"content": text})
    assert resp.status_code == 200
    body = resp.json()
    assert body["verified"] is True
    assert get_pii_action("aadhaar") == REDACT
    assert any(
        d["type"] == "aadhaar" and text[d["start"]:d["end"]] == aadhaar_val
        for d in body["detections"]
    ), (text, body["detections"])
    assert not any(d["type"] == "postcode" for d in body["detections"]), body["detections"]
    assert aadhaar_val not in body["sanitized_content"]
    assert "[REDACTED:aadhaar]" in body["sanitized_content"]


def test_unrelated_twelve_digit_identifiers_not_classified_as_aadhaar():
    non_aadhaar = "Order Number: 999988887777\n000444444440 pm_usBankAccount_invalidCurrency"
    dets = main.detect_all_pii(non_aadhaar)
    assert not any(d["type"] == "aadhaar" for d in dets), dets


# ---------------------------------------------------------------------------
# PART 7 & 8 — OUTGOING VERIFICATION & FAIL-CLOSED LLM GATE
# ---------------------------------------------------------------------------


def test_verification_failure_blocks_llm_gate_and_only_verified_reaches_ollama(monkeypatch):
    sent = []
    monkeypatch.setattr(main, "ask_ollama", lambda **kw: sent.append(kw) or "Verified answer")

    safe_form = (
        "Customer Name: Ananya Rao\n"
        "Email: ananya.rao@example.com\n"
        "Phone: +91 98765 43210\n"
        "Date of Birth: 15/08/2001\n"
        "Card Number: 4111 1111 1111 1111\n"
        "Expiry Date: 12/30\n"
        "CVV: 739\n"
        "Aadhaar: 9999-8888-7777"
    )
    ok_resp = client.post("/api/ask", json={"content": safe_form, "question": "What fields are present?"})
    assert ok_resp.status_code == 200
    assert len(sent) == 1
    outbound = sent[0]["sanitized_page_content"]
    for secret in ("ananya.rao@example.com", "+91 98765 43210", "15/08/2001", "4111 1111 1111 1111", "12/30", "739", "9999-8888-7777"):
        assert secret not in outbound
    for placeholder in ("[REDACTED:email]", "[REDACTED:phone_number]", "[REDACTED:date_of_birth]", "[REDACTED:credit_debit_card]", "[REDACTED:card_expiry]", "[REDACTED:cvv]", "[REDACTED:aadhaar]"):
        assert placeholder in outbound

    # Fail-closed guard: if outgoing verification fails, /api/ask returns 422 and never calls ask_ollama
    monkeypatch.setattr(main, "verify_sanitization", lambda *a, **kw: (False, [{"type": "email", "start": 0, "end": 5, "source": "regex"}]))
    blocked_resp = client.post("/api/ask", json={"content": "Email: a@example.com", "question": "Read this."})
    assert blocked_resp.status_code == 422
    assert len(sent) == 1
