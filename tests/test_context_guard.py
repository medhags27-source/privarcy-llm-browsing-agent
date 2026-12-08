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
    resp_block = client.post("/api/capture", json={"content": personal_text})
    assert resp_block.status_code == 422
    assert "date" in resp_block.json()["detail"]["warning_categories"]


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
    resp_block = client.post("/api/capture", json={"content": auth_url})
    assert resp_block.status_code == 422
    assert "url" in resp_block.json()["detail"]["warning_categories"]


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
    monkeypatch.setattr(main, "ask_ollama", lambda **kw: llm_calls.append(kw))

    resp = client.post(
        "/api/ask",
        json={
            "content": "Order Checkout\nItem: Wireless Keyboard\nDelivery: Standard",
            "question": "Should this ship to Bengaluru?",
        },
    )
    assert resp.status_code == 422
    detail = resp.json()["detail"]
    assert "city" in detail["warning_categories"]
    assert llm_calls == []
