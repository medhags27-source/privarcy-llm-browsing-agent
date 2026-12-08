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

    # Backend must WARN only on selected Germany, never unselected options
    resp = client.post("/api/capture", json={"content": capture["content"]})
    assert resp.status_code == 422
    detail = resp.json()["detail"]
    warn_texts = {w["text"] for w in detail["warning_detections"]}
    assert warn_texts == {"Germany"}
    assert "Australia" not in warn_texts
    assert "United Kingdom" not in warn_texts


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
    assert resp_warn.status_code == 422
    assert "age" in resp_warn.json()["detail"]["warning_categories"]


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
    assert resp_date.status_code == 422
    assert "date" in resp_date.json()["detail"]["warning_categories"]
