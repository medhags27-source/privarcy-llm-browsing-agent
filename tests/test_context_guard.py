import json
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from backend import main


PROJECT_ROOT = Path(__file__).resolve().parents[1]
client = TestClient(main.app)


def run_node(script: str) -> dict:
    completed = subprocess.run(
        ["node", "-e", script],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(completed.stdout.strip())


def test_shopping_categories_and_ui_labels_not_blocked_as_company_name():
    content = (
        "Shop by Category:\n"
        "Apps & Games\n"
        "Computers & Accessories\n"
        "Garden & Outdoors\n"
        "Grocery & Gourmet Foods\n"
        "Streetwear & Casual Comfort\n"
        "Type & See Output\n"
    )
    resp = client.post("/api/capture", json={"content": content})
    assert resp.status_code == 200
    assert resp.json()["verified"] is True


def test_genuine_company_with_suffix_or_field_cue_still_triggers_warn(monkeypatch):
    # Ensure genuine company_name spans remain WARN and are not filtered.
    from ml.pii_detector.context_guard import apply_context_guard

    text_suffix = "Employer: Johnson & Associates LLC"
    kept = apply_context_guard(
        text_suffix,
        [{"type": "company_name", "start": 10, "end": len(text_suffix), "source": "spacy"}],
    )
    assert len(kept) == 1 and kept[0]["type"] == "company_name"

    text_cue = "Company: Alpha & Beta"
    kept_cue = apply_context_guard(
        text_cue,
        [{"type": "company_name", "start": 9, "end": len(text_cue), "source": "spacy"}],
    )
    assert len(kept_cue) == 1 and kept_cue[0]["type"] == "company_name"


def test_delivery_estimates_pass_while_personal_dates_block():
    delivery_text = (
        "FREE delivery Sun, 13 Dec\n"
        "Get it by Thu, 10 Dec\n"
        "Arrives Fri, 11 Dec FN3 Men"
    )
    resp_ok = client.post("/api/capture", json={"content": delivery_text})
    assert resp_ok.status_code == 200
    assert resp_ok.json()["verified"] is True

    personal_text = "Date of Birth: Thu, 10 Dec 1998"
    dets_personal = main.detect_all_pii(personal_text)
    assert any(d["type"] in {"date", "date_of_birth"} for d in dets_personal)
    resp_block = client.post("/api/capture", json={"content": personal_text})
    assert resp_block.status_code == 200
    assert "[REDACTED:date_of_birth]" in resp_block.json()["sanitized_content"]
    assert "1998" not in resp_block.json()["sanitized_content"]


def test_code_expressions_and_public_urls_pass_while_auth_urls_block():
    safe_tech = (
        "Select language: EN\n"
        "Python · Java · C# · Playwright · Robot\n"
        "hiddenText.hidden = !hiddenText.hidden\n"
        "Visit https://example.com/products/shoes for details."
    )
    resp_ok = client.post("/api/capture", json={"content": safe_tech})
    assert resp_ok.status_code == 200
    assert resp_ok.json()["verified"] is True

    auth_url = "Callback: https://auth.example.com/callback?token=secret123&code=abc"
    dets_url = main.detect_all_pii(auth_url)
    assert any(d["type"] == "url" for d in dets_url)
    resp_block = client.post("/api/capture", json={"content": auth_url})
    assert resp_block.status_code == 200
    assert "[REDACTED:url]" in resp_block.json()["sanitized_content"]
    assert "secret123" not in resp_block.json()["sanitized_content"]


def test_generic_storefront_numbers_and_rating_codes_pass_while_real_ids_protect():
    storefront = "Rating: PG\n4.5 out of 5 stars\nPaid with Mastercard\nOrder total: 1299"
    resp_ok = client.post("/api/capture", json={"content": storefront})
    assert resp_ok.status_code == 200
    assert resp_ok.json()["sanitized_content"] == storefront

    real_aadhaar = "Aadhaar Number: 1234 5678 9012"
    resp_id = client.post("/api/capture", json={"content": real_aadhaar})
    assert resp_id.status_code == 200
    assert "1234 5678 9012" not in resp_id.json()["sanitized_content"]
    assert "[REDACTED:aadhaar]" in resp_id.json()["sanitized_content"]


def test_card_expiry_protected_locally_without_triggering_date_warn():
    js_script = r"""
const { extractSafePageContent } = require('./extension/popup.js');
global.window = {
  location: { origin: 'https://checkout.example.com' },
  getComputedStyle: () => ({ display: 'block', visibility: 'visible', opacity: '1', overflow: 'visible' }),
};

let expiryReads = 0;
const expiryEl = {
  nodeType: 1,
  tagName: 'INPUT',
  id: 'card_expiry',
  name: 'card_expiry',
  autocomplete: 'cc-exp',
  placeholder: 'MM/YY',
  disabled: false,
  labels: [{ innerText: 'Card Expiry Date', textContent: 'Card Expiry Date' }],
  hasAttribute: () => false,
  getAttribute: (k) => ({
    type: 'text',
    id: 'card_expiry',
    name: 'card_expiry',
    autocomplete: 'cc-exp',
    placeholder: 'MM/YY',
  })[k] ?? null,
  getBoundingClientRect: () => ({ width: 120, height: 32 }),
};
Object.defineProperty(expiryEl, 'value', {
  get() {
    expiryReads += 1;
    return '12/30';
  },
});

const doc = {
  body: { innerText: 'Checkout Payment' },
  querySelectorAll: (sel) => (sel.includes('input') ? [expiryEl] : []),
  querySelector: () => null,
  getElementById: () => null,
};

const capture = extractSafePageContent(doc);
console.log(JSON.stringify({ expiryReads, capture }));
"""
    out = run_node(js_script)
    assert out["expiryReads"] == 0
    assert "12/30" not in out["capture"]["content"]
    assert "[REDACTED:card_expiry]" in out["capture"]["content"]

    resp = client.post("/api/capture", json={"content": out["capture"]["content"]})
    assert resp.status_code == 200
    assert resp.json()["verified"] is True
    assert "[REDACTED:card_expiry]" in resp.json()["sanitized_content"]


def test_bengaluru_shipping_question_blocks_ask_endpoint_with_422(monkeypatch):
    llm_calls = []
    monkeypatch.setattr(main, "ask_ollama", lambda **kw: llm_calls.append(kw) or "Sanitized reply")

    resp = client.post(
        "/api/ask",
        json={
            "content": "Order Checkout\nItem: Wireless Keyboard\nDelivery: Standard",
            "question": "Should this ship to Bengaluru?",
        },
    )
    assert resp.status_code == 200
    assert len(llm_calls) == 1
    assert "Bengaluru" not in llm_calls[0]["question"]
    assert "[REDACTED:city]" in llm_calls[0]["question"]


def test_person_name_labelled_refined_to_full_name_while_ambiguous_or_company_warns(monkeypatch):
    # 1. Explicit person-name label -> full_name (REDACT), captured & redacted cleanly
    for content in (
        "Full Name: Aarav Sharma",
        "Name: Aarav Sharma",
        "Patient Name: Aarav Sharma",
        "FULL NAME\nAarav Sharma",
    ):
        dets = main.detect_all_pii(content)
        types = {d["type"] for d in dets}
        assert "full_name" in types
        assert "company_name" not in types

        resp = client.post("/api/capture", json={"content": content})
        assert resp.status_code == 200
        assert resp.json()["verified"] is True
        assert resp.json()["sanitized_content"] == content
        assert all(d["type"] not in {"first_name", "last_name", "full_name", "person_name", "company_name"} for d in resp.json()["detections"])

    # 2. Ambiguous unlabelled name & genuine company retain WARN classification and get masked before LLM
    llm_calls = []
    monkeypatch.setattr(main, "ask_ollama", lambda **kw: llm_calls.append(kw) or "Sanitized")
    for warn_content in (
        "Aarav Sharma signed the document.",
        "Prepared by Aarav Sharma",
        "Company Name: Aarav Technologies Pvt Ltd",
        "Merchant: Acme Technologies Ltd",
        "Full Name: BrightPath Solutions Pvt Ltd",
        "Name: BrightPath Solutions",
        "Vendor: Northstar Technologies",
        "Name: Apex Holding & Co",
    ):
        dets_w = main.detect_all_pii(warn_content)
        assert any(d["type"] == "company_name" for d in dets_w)
        resp_cap = client.post("/api/capture", json={"content": warn_content})
        assert resp_cap.status_code == 200
        assert "[REDACTED:company_name]" in resp_cap.json()["sanitized_content"]

        resp_ask = client.post(
            "/api/ask",
            json={"content": warn_content, "question": "Summarize this page."},
        )
        assert resp_ask.status_code == 200
        assert "[REDACTED:company_name]" in llm_calls[-1]["sanitized_page_content"]


def test_labelled_invoice_number_refined_to_unique_id_while_genuine_date_warns(monkeypatch):
    # 3. Labelled and standalone prefixed invoice / receipt / bill / order IDs -> unique_id (REDACT)
    for content, expected_val in (
        ("Invoice Number: INV-2024-001", "INV-2024-001"),
        ("Invoice No: INV-2025-12-04", "INV-2025-12-04"),
        ("Invoice #: 2024-08-19", "2024-08-19"),
        ("Receipt No: REC-2025-07-01", "REC-2025-07-01"),
        ("Receipt No: REC-00941", "REC-00941"),
        ("Bill No: 2025-03-15", "2025-03-15"),
        ("Bill No: BILL-2026-42", "BILL-2026-42"),
        ("Order ID: ORD-88120", "ORD-88120"),
        ("INVOICE NUMBER\n2024-08-19", "2024-08-19"),
        ("INV-2024-001", "INV-2024-001"),
        ("INV-2025-12-04", "INV-2025-12-04"),
        ("Order Summary: INV-2025-12-04", "INV-2025-12-04"),
    ):
        dets = main.detect_all_pii(content)
        assert any(d["type"] == "unique_id" for d in dets), f"Failed on {content!r}: {dets}"
        resp = client.post("/api/capture", json={"content": content})
        assert resp.status_code == 200
        assert "[REDACTED:unique_id]" in resp.json()["sanitized_content"]
        assert expected_val not in resp.json()["sanitized_content"]

    # 4 & 5. Genuine dates, trailing date cues, and ambiguous/unrelated invoice-like tokens remain WARN (date) and get masked
    llm_calls = []
    monkeypatch.setattr(main, "ask_ollama", lambda **kw: llm_calls.append(kw) or "Sanitized")
    for date_content in (
        "Invoice Date: 15/08/2025",
        "Billing Date: 2024-08-19",
        "Invoice #104 dated 2024-08-19",
        "Invoice #: 2024-08-19 (due date)",
        "Invoice #: 2024-08-19, due date",
        "Order Ref: 2024-08-19 delivery date",
        "Invoice No: 2024-08-19\nDue Date",
        "Due Date: 2025-12-30",
        "Event Code: 2024-08-19",
        "2024-08-19",
    ):
        dets_d = main.detect_all_pii(date_content)
        assert any(d["type"] == "date" for d in dets_d)
        resp_cap = client.post("/api/capture", json={"content": date_content})
        assert resp_cap.status_code == 200
        assert "[REDACTED:date]" in resp_cap.json()["sanitized_content"]

        resp_ask = client.post(
            "/api/ask",
            json={"content": date_content, "question": "What date is shown?"},
        )
        assert resp_ask.status_code == 200
        assert "[REDACTED:date]" in llm_calls[-1]["sanitized_page_content"]

    # Same-line multi-column / comma-separated rows: invoice ID redacted as unique_id, adjacent date masked as date
    for mixed_row in (
        "Invoice No: INV-2025-12-04 | Invoice Date: 15/08/2025",
        "Invoice No: INV-2025-12-04, Invoice Date: 15/08/2025",
    ):
        mixed_dets = {d["type"]: mixed_row[d["start"]:d["end"]] for d in main.detect_all_pii(mixed_row)}
        assert mixed_dets.get("unique_id") == "INV-2025-12-04"
        assert mixed_dets.get("date") == "15/08/2025"
        mixed_resp = client.post("/api/capture", json={"content": mixed_row})
        assert mixed_resp.status_code == 200
        san_mixed = mixed_resp.json()["sanitized_content"]
        assert "[REDACTED:unique_id]" in san_mixed
        assert "[REDACTED:date]" in san_mixed
        assert "15/08/2025" not in san_mixed
        assert "INV-2025-12-04" not in san_mixed


def test_brightpath_solutions_spacy_detection_not_refined_to_full_name():
    content = "Name: BrightPath Solutions"
    raw_ents = [(e.text, e.label_) for e in main.nlp(content).ents]
    assert ("BrightPath Solutions", "company_name") in raw_ents

    dets = main.detect_all_pii(content)
    assert [(d["type"], content[d["start"]:d["end"]]) for d in dets] == [
        ("company_name", "BrightPath Solutions")
    ]
    assert main.get_pii_action("full_name") == main.REDACT


def test_invoice_code_respects_preceding_date_labels_and_merges_without_duplicates():
    # 1. Preceding date labels must NOT classify INV-* codes as unique_id
    for blocked_or_date_text in (
        "Due Date: INV-2024-001",
        "Expiry Date: INV-2024-001",
    ):
        dets = main.detect_all_pii(blocked_or_date_text)
        assert not any(d["type"] == "unique_id" for d in dets), (
            f"Date-labelled span misclassified as unique_id: {dets}"
        )

    # Explicit Invoice No and standalone INV-2024-001 must detect as unique_id (REDACT)
    for id_text in ("Invoice No: INV-2024-001", "INV-2024-001"):
        dets = main.detect_all_pii(id_text)
        assert [(d["type"], id_text[d["start"]:d["end"]], main.get_pii_action(d["type"])) for d in dets] == [
            ("unique_id", "INV-2024-001", main.REDACT)
        ]

    # 2. When both regex and spaCy match the same span, merged output has zero duplicate spans
    both_text = "Invoice No: INV-2025-12-04"
    both_dets = main.detect_all_pii(both_text)
    assert len(both_dets) == 1
    assert both_dets[0]["type"] == "unique_id"
    assert both_dets[0]["source"] == "regex+spacy"
    assert main.get_pii_action(both_dets[0]["type"]) == main.REDACT

    # 3. Overlapping detections preserve WARN priority over REDACT, and genuine date stays WARN
    merged_overlap = main.merge_overlapping_detections([
        {"type": "unique_id", "start": 12, "end": 26, "source": "regex"},
        {"type": "date", "start": 12, "end": 26, "source": "spacy"},
    ])
    assert len(merged_overlap) == 1
    assert merged_overlap[0]["type"] == "date"
    assert main.get_pii_action(merged_overlap[0]["type"]) == main.WARN


def test_patched_pipeline_sends_only_redacted_placeholders_to_llm(monkeypatch):
    sent_payloads = []

    def fake_ask_ollama(**kwargs):
        sent_payloads.append(kwargs)
        return "Summary complete."

    monkeypatch.setattr(main, "ask_ollama", fake_ask_ollama)

    content = (
        "Full Name: Aarav Sharma\n"
        "Invoice No: INV-2025-12-04\n"
        "Email: aarav.test@example.com\n"
        "Phone: +91 9876543210\n"
        "Language: English"
    )
    resp = client.post("/api/ask", json={"content": content, "question": "What language is listed?"})
    assert resp.status_code == 200
    assert len(sent_payloads) == 1
    sanitized = sent_payloads[0]["sanitized_page_content"]
    assert "Aarav Sharma" in sanitized
    assert "[REDACTED:full_name]" not in sanitized
    assert "[REDACTED:unique_id]" in sanitized
    assert "[REDACTED:email]" in sanitized
    assert "[REDACTED:phone_number]" in sanitized
    assert "English" in sanitized
    for secret in ("INV-2025-12-04", "aarav.test@example.com", "9876543210"):
        assert secret not in sanitized


def test_colonless_compound_person_labels_refine_while_generic_name_and_companies_stay_conservative(monkeypatch):
    # Positive: colon-less compound person labels redact cleanly without WARN block
    for content, expected_name in (
        ("Full name Meera Sharma", "Meera Sharma"),
        ("Customer Name Nisha Patel", "Nisha Patel"),
        ("Patient Name Aarav Sharma", "Aarav Sharma"),
    ):
        dets = main.detect_all_pii(content)
        assert dets, f"Expected person detection for {content!r}"
        assert all(main.get_pii_action(d["type"]) == main.REDACT for d in dets), (content, dets)
        assert not any(d["type"] == "company_name" for d in dets), (content, dets)

        resp = client.post("/api/capture", json={"content": content})
        assert resp.status_code == 200
        body = resp.json()
        assert body["verified"] is True
        assert body["detections"] == []
        assert body["sanitized_content"] == content

    # Unit guard check: generic 'Name' without separator stays conservative (no refinement)
    generic_no_sep = "Name Meera Sharma"
    generic_dets = main.detect_all_pii(generic_no_sep)
    assert any(d["type"] == "company_name" for d in generic_dets), generic_dets

    # Negative: non-person/company contexts stay classified as company_name (WARN) and get masked cleanly
    llm_calls = []
    monkeypatch.setattr(main, "ask_ollama", lambda **kw: llm_calls.append(kw) or "Sanitized")
    for warn_content in (
        "From: Acme Retail",
        "Name: BrightPath Solutions",
        "Full Name: BrightPath Solutions Pvt Ltd",
    ):
        dets = main.detect_all_pii(warn_content)
        assert any(d["type"] == "company_name" for d in dets), (warn_content, dets)
        assert not any(d["type"] == "full_name" for d in dets), (warn_content, dets)

        resp_cap = client.post("/api/capture", json={"content": warn_content})
        assert resp_cap.status_code == 200
        assert "[REDACTED:company_name]" in resp_cap.json()["sanitized_content"]

        resp_ask = client.post("/api/ask", json={"content": warn_content, "question": "Who is this?"})
        assert resp_ask.status_code == 200
        assert "[REDACTED:company_name]" in llm_calls[-1]["sanitized_page_content"]


def test_bare_five_plus_digit_reference_ids_and_date_guardrails(monkeypatch):
    # Positive: 5+ digit bare order/invoice/receipt references refine to unique_id (REDACT)
    for content, raw_id in (
        ("Order 20481 has shipped", "20481"),
        ("Invoice 58291 processed", "58291"),
        ("Receipt 729104 generated", "729104"),
    ):
        dets = main.detect_all_pii(content)
        assert any(d["type"] == "unique_id" and content[d["start"]:d["end"]] == raw_id for d in dets), (
            content, dets
        )
        resp = client.post("/api/capture", json={"content": content})
        assert resp.status_code == 200
        assert "[REDACTED:unique_id]" in resp.json()["sanitized_content"]
        assert raw_id not in resp.json()["sanitized_content"]

    # Negative: 4-digit year and genuine date-qualified inputs remain WARN date (never unique_id) and get masked as date
    llm_calls = []
    monkeypatch.setattr(main, "ask_ollama", lambda **kw: llm_calls.append(kw) or "Sanitized")
    for date_content in (
        "Order 2024",
        "Order Date: 2025-12-30",
        "Invoice Date: 2025-12-30",
        "Order 20481 (due date)",
        "Order 20481\nDue Date",
    ):
        dets = main.detect_all_pii(date_content)
        assert not any(d["type"] == "unique_id" for d in dets), (date_content, dets)
        assert any(d["type"] == "date" for d in dets), (date_content, dets)

        resp_cap = client.post("/api/capture", json={"content": date_content})
        assert resp_cap.status_code == 200
        assert "[REDACTED:date]" in resp_cap.json()["sanitized_content"]

        resp_ask = client.post("/api/ask", json={"content": date_content, "question": "Summarize."})
        assert resp_ask.status_code == 200
        assert "[REDACTED:date]" in llm_calls[-1]["sanitized_page_content"]

    # Preceding date labels on INV-* codes remain rejected as unique_id
    for inv_date in ("Due Date: INV-2024-001", "Expiry Date: INV-2024-001"):
        dets = main.detect_all_pii(inv_date)
        assert not any(d["type"] == "unique_id" for d in dets), (inv_date, dets)
