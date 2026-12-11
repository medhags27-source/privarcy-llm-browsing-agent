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


def test_dropdown_excludes_unselected_country_options_and_keeps_selected():
    """
    Reproduces a checkout page where <select> has Germany selected and
    Australia / United Kingdom unselected inside <optgroup>.
    Only the selected country (Germany) should be emitted and trigger WARN.
    """
    js_script = r"""
const { extractSafePageContent } = require('./extension/popup.js');

// Minimal DOM mock implementing TreeWalker over body text nodes
function makeTextNode(text, parentElement) {
  return { nodeType: 3, nodeValue: text, parentElement };
}

function makeEl(tagName, attrs = {}, parentElement = null) {
  return {
    nodeType: 1,
    tagName,
    id: attrs.id || '',
    name: attrs.name || '',
    disabled: Boolean(attrs.disabled),
    labels: attrs.labels || [],
    selectedOptions: attrs.selectedOptions || [],
    parentElement,
    hasAttribute: () => false,
    getAttribute: (k) => attrs[k] ?? null,
    getBoundingClientRect: () => ({ width: 200, height: 30 }),
  };
}

global.NodeFilter = { SHOW_TEXT: 4, FILTER_ACCEPT: 1, FILTER_REJECT: 2 };
global.window = {
  location: { origin: 'https://shop.example.com' },
  getComputedStyle: () => ({ display: 'block', visibility: 'visible', opacity: '1', overflow: 'visible' }),
};

const body = makeEl('BODY');
const heading = makeEl('H1', {}, body);
const labelEl = makeEl('LABEL', { for: 'country' }, body);
const selectEl = makeEl('SELECT', {
  id: 'country',
  name: 'country',
  labels: [{ innerText: 'Country', textContent: 'Country' }],
  selectedOptions: [{ textContent: 'Germany', value: 'de', disabled: false }],
}, labelEl);
const optGroup = makeEl('OPTGROUP', { label: 'Other' }, selectEl);
const optSelected = makeEl('OPTION', {}, optGroup);
const optAustralia = makeEl('OPTION', {}, optGroup);
const optUK = makeEl('OPTION', {}, optGroup);

const textNodes = [
  makeTextNode('Checkout Page', heading),
  makeTextNode('Country', labelEl),
  makeTextNode('Germany', optSelected),
  makeTextNode('Australia', optAustralia),
  makeTextNode('United Kingdom', optUK),
];

const mockDoc = {
  body,
  createTreeWalker(root, what, filter) {
    let idx = 0;
    return {
      nextNode() {
        while (idx < textNodes.length) {
          const n = textNodes[idx++];
          if (filter.acceptNode(n) === NodeFilter.FILTER_ACCEPT) {
            return n;
          }
        }
        return null;
      },
    };
  },
  querySelectorAll: (sel) => (sel.includes('input') ? [selectEl] : []),
  querySelector: () => null,
  getElementById: () => null,
};

const capture = extractSafePageContent(mockDoc);
console.log(JSON.stringify(capture));
"""
    capture = run_node(js_script)
    assert "Country: Germany" in capture["content"]
    assert "Australia" not in capture["content"]
    assert "United Kingdom" not in capture["content"]

    # Backend masks only selected Germany (country WARN -> [REDACTED:country]), never unselected options
    resp = client.post("/api/capture", json={"content": capture["content"]})
    assert resp.status_code == 200
    body = resp.json()
    assert body["verified"] is True
    assert "[REDACTED:country]" in body["sanitized_content"]
    assert "Germany" not in body["sanitized_content"]
    assert "Australia" not in body["sanitized_content"]
    assert "United Kingdom" not in body["sanitized_content"]
    assert any(
        d["type"] == "country" and capture["content"][d["start"]:d["end"]] == "Germany"
        for d in body["detections"]
    )


def test_unselected_placeholder_country_option_does_not_leak_static_list():
    js_script = r"""
const { extractSafePageContent } = require('./extension/popup.js');

global.window = {
  location: { origin: 'https://shop.example.com' },
  getComputedStyle: () => ({ display: 'block', visibility: 'visible', opacity: '1', overflow: 'visible' }),
};

const selectEl = {
  nodeType: 1,
  tagName: 'SELECT',
  id: 'country-select',
  name: 'country',
  disabled: false,
  labels: [{ innerText: 'Shipping Country', textContent: 'Shipping Country' }],
  selectedOptions: [{ textContent: 'Select country', value: '', disabled: false }],
  hasAttribute: () => false,
  getAttribute: () => null,
  getBoundingClientRect: () => ({ width: 200, height: 30 }),
};

const doc = {
  body: { innerText: 'Product Catalog' },
  querySelectorAll: (sel) => (sel.includes('input') ? [selectEl] : []),
  querySelector: () => null,
  getElementById: () => null,
};

console.log(JSON.stringify(extractSafePageContent(doc)));
"""
    capture = run_node(js_script)
    assert "Select country" not in capture["content"]
    assert capture["capturedFields"][0]["hasValue"] is False


def test_generic_age_numbers_pass_while_personal_age_blocks():
    product_text = "2 years warranty\nPack of 6 batteries\n12 months EMI"
    resp_ok = client.post("/api/capture", json={"content": product_text})
    assert resp_ok.status_code == 200
    assert resp_ok.json()["verified"] is True

    personal_age = "Patient Profile\nAge: 34"
    resp_warn = client.post("/api/capture", json={"content": personal_age})
    assert resp_warn.status_code == 200
    body_age = resp_warn.json()
    assert body_age["verified"] is True
    assert "[REDACTED:age]" in body_age["sanitized_content"]
    assert "34" not in body_age["sanitized_content"]
    assert any(d["type"] == "age" for d in body_age["detections"])


def test_cross_origin_payment_iframe_reported_as_partial_with_origin():
    js_script = r"""
const { extractSafePageContent, mergeFrameCaptures } = require('./extension/popup.js');

global.window = {
  location: { origin: 'http://127.0.0.1:8099' },
  getComputedStyle: () => ({ display: 'block', visibility: 'visible', opacity: '1', overflow: 'visible' }),
};

const paymentIframe = {
  nodeType: 1,
  tagName: 'IFRAME',
  id: 'payment-frame',
  contentDocument: null,
  hasAttribute: () => false,
  getAttribute: (k) => (k === 'src' ? 'http://127.0.0.1:8098/payment_iframe_test.html?session=secret' : null),
  getBoundingClientRect: () => ({ width: 400, height: 220 }),
};

const topDoc = {
  body: { innerText: 'Checkout Page' },
  querySelectorAll: (sel) => (sel.includes('iframe') ? [paymentIframe] : []),
  querySelector: () => null,
  getElementById: () => null,
};

const topCapture = extractSafePageContent(topDoc);
const merged = mergeFrameCaptures([{ frameId: 0, result: topCapture }]);
console.log(JSON.stringify(merged));
"""
    merged = run_node(js_script)
    cov = merged["coverage"]
    assert cov["status"] == "partial"
    assert cov["visibleCrossOriginIframes"] == 1
    # Must record origin only, never query tokens
    assert cov["crossOriginFrameOrigins"] == ["http://127.0.0.1:8098"]
    assert "session=secret" not in json.dumps(merged)


def test_shopping_and_programming_questions_succeed_when_sanitized(monkeypatch):
    monkeypatch.setattr(main, "ask_ollama", lambda **kw: "Wireless Headphones cost 1299.")
    resp = client.post(
        "/api/ask",
        json={
            "content": "Apps & Games\nWireless Headphones\nOrder total: 1299\nFREE delivery Sun, 13 Dec",
            "question": "What is the order total?",
        },
    )
    assert resp.status_code == 200
    assert resp.json()["verified"] is True

    monkeypatch.setattr(main, "ask_ollama", lambda **kw: "The snippet uses Java and Python.")
    resp_code = client.post(
        "/api/ask",
        json={
            "content": "Python · Java · C#\nhiddenText.hidden = !hiddenText.hidden",
            "question": "Which programming languages are listed?",
        },
    )
    assert resp_code.status_code == 200
    assert resp_code.json()["verified"] is True


def test_generic_date_still_warns_while_card_expiry_is_locally_protected():
    resp_date = client.post("/api/capture", json={"content": "Meeting date: 12/30"})
    assert resp_date.status_code == 200
    body = resp_date.json()
    assert body["verified"] is True
    assert "[REDACTED:date]" in body["sanitized_content"]
    assert "12/30" not in body["sanitized_content"]
    assert any(d["type"] == "date" for d in body["detections"])


def test_stripe_card_numbers_not_masked_as_county_or_date_and_redacted():
    # Card numbers adjacent to network names (including 15-digit Amex) must stay REDACT credit_debit_card,
    # never swallowed into county or date by partial spaCy overlaps.
    samples = [
        ("Mastercard 5555 5555 5555 4444", "5555 5555 5555 4444"),
        ("JCB 3566 0020 2036 0505", "3566 0020 2036 0505"),
        ("American Express 3714 496353 98431", "3714 496353 98431"),
    ]
    for line, card_num in samples:
        dets = main.detect_all_pii(line)
        card_dets = [d for d in dets if d["type"] == "credit_debit_card"]
        assert any(line[d["start"]:d["end"]] == card_num for d in card_dets), (line, dets)
        assert not any(d["type"] in {"county", "date"} for d in dets), (line, dets)

    # Without a standalone WARN brand name, card line redacts cleanly via /api/capture
    clean_card_resp = client.post(
        "/api/capture",
        json={"content": "Mastercard 5555 5555 5555 4444\nJCB 3566 0020 2036 0505"},
    )
    assert clean_card_resp.status_code == 200
    sanitized = clean_card_resp.json()["sanitized_content"]
    assert "[REDACTED:credit_debit_card]" in sanitized
    assert "5555 5555 5555 4444" not in sanitized
    assert "3566 0020 2036 0505" not in sanitized


def test_stripe_api_terms_urls_age_and_iso_codes_filtered_while_real_warn_blocks(monkeypatch):
    api_doc = (
        "Card numbers\nPaymentMethods\nTokens\n"
        "Use a PaymentMethod such as pm_card_visa.\n"
        "curl https://api.stripe.com/v1/payment_intents -u sk_test_123:\n"
        "invalid_cvc : Use a two-digit number, such as 99 .\n"
        "Handle processing in your return URL UI and show a pending state.\n"
        "3DS Frictionless flow OK\n"
        "Argentina (AR)\nCanada (CA)\nPanama (PA)\n"
        "000444444440 pm_usBankAccount_invalidCurrency"
    )
    dets = main.detect_all_pii(api_doc)
    warn_items = [(d["type"], api_doc[d["start"]:d["end"]]) for d in dets if main.get_pii_action(d["type"]) == main.WARN]
    for fp_val in ("PaymentMethods", "PaymentMethod", "99", "UI", "OK", "AR", "CA", "PA", "https://api.stripe.com/v1/payment_intents", "000444444440"):
        assert all(span != fp_val for _, span in warn_items), (fp_val, warn_items)

    # Genuine sensitive URLs, genuine ages, genuine states, and genuine test dates stay WARN-classified and get masked before reaching LLM
    sent_payloads = []
    monkeypatch.setattr(main, "ask_ollama", lambda **kw: sent_payloads.append(kw) or "Sanitized answer")
    for sensitive_text, expected_warn, raw_secret in (
        ("https://checkout.example.com/payment", "url", "https://checkout.example.com/payment"),
        ("Age: 99", "age", "99"),
        ("Shipping State: CA", "state", "CA"),
        ("Use a valid future date, such as 12/34 .", "date", "12/34"),
    ):
        resp = client.post("/api/capture", json={"content": sensitive_text})
        assert resp.status_code == 200, (sensitive_text, resp.text)
        body = resp.json()
        assert body["verified"] is True
        assert f"[REDACTED:{expected_warn}]" in body["sanitized_content"]
        assert raw_secret not in body["sanitized_content"]

        ask_resp = client.post("/api/ask", json={"content": sensitive_text, "question": "Summarize."})
        assert ask_resp.status_code == 200
        assert raw_secret not in sent_payloads[-1]["sanitized_page_content"]
        assert f"[REDACTED:{expected_warn}]" in sent_payloads[-1]["sanitized_page_content"]


def test_extension_extracts_table_cells_as_separate_lines():
    script = r"""
const { extractSafePageContent } = require('./extension/popup.js');
global.NodeFilter = { SHOW_TEXT: 4, FILTER_ACCEPT: 1, FILTER_REJECT: 2 };
global.window = {
  location: { origin: 'https://docs.stripe.com' },
  getComputedStyle: (el) => ({
    display: el.tagName === 'TD' ? 'table-cell' : (el.tagName === 'TR' ? 'table-row' : 'block'),
    visibility: 'visible',
    opacity: '1',
    overflow: 'visible',
  }),
};
const body = { tagName: 'BODY', hasAttribute: () => false, getAttribute: () => null };
const tr = { tagName: 'TR', parentElement: body, hasAttribute: () => false, getAttribute: () => null };
const tdBrand = { tagName: 'TD', parentElement: tr, hasAttribute: () => false, getAttribute: () => null };
const tdCard = { tagName: 'TD', parentElement: tr, hasAttribute: () => false, getAttribute: () => null };
const nodes = [
  { nodeValue: 'Mastercard', parentElement: tdBrand },
  { nodeValue: '5555 5555 5555 4444', parentElement: tdCard },
];
const doc = {
  body,
  createTreeWalker(_root, _what, filter) {
    let idx = 0;
    return {
      nextNode() {
        while (idx < nodes.length) {
          const n = nodes[idx++];
          if (filter.acceptNode(n) === 1) return n;
        }
        return null;
      },
    };
  },
  querySelectorAll: () => [],
  querySelector: () => null,
  getElementById: () => null,
};
console.log(JSON.stringify(extractSafePageContent(doc)));
"""
    res = run_node(script)
    assert res["pageText"] == "Mastercard\n5555 5555 5555 4444"
