import json
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
POPUP_JS = PROJECT_ROOT / "extension" / "popup.js"


def run_node_test(script_body: str) -> dict:
    completed = subprocess.run(
        ["node", "-e", script_body],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(completed.stdout.strip())


def test_secrets_never_read_or_sent_in_outbound_request_bodies():
    js_test = r"""
const { extractSafePageContent, verifySanitizedResponse, buildAskPayload } = require('./extension/popup.js');

let secretReads = 0;

function makeElement({
  tagName = 'INPUT',
  type = 'text',
  id = '',
  name = '',
  placeholder = '',
  autocomplete = '',
  ariaLabel = '',
  labels = [],
  value = '',
  disabled = false,
  hidden = false,
  ariaHidden = null,
  display = 'block',
  opacity = '1',
  width = 200,
  height = 32,
  selectedText = '',
  secretTrap = false,
}) {
  const attrs = {
    type,
    id,
    name,
    placeholder,
    autocomplete,
    'aria-label': ariaLabel,
    'aria-hidden': ariaHidden,
  };
  const el = {
    nodeType: 1,
    tagName,
    id,
    name,
    placeholder,
    autocomplete,
    disabled,
    labels: labels.map((text) => ({ innerText: text, textContent: text })),
    selectedOptions: tagName === 'SELECT' ? [{ textContent: selectedText, disabled: false }] : [],
    hasAttribute: (k) => (k === 'hidden' ? hidden : false),
    getAttribute: (k) => attrs[k] ?? null,
    getBoundingClientRect: () => ({ width, height }),
    _style: { display, visibility: 'visible', opacity, overflow: 'visible' },
  };
  if (secretTrap) {
    Object.defineProperty(el, 'value', {
      get() {
        secretReads += 1;
        return value;
      },
    });
  } else {
    el.value = value;
  }
  return el;
}

global.window = {
  getComputedStyle: (el) => el._style,
};

const controls = [
  makeElement({ id: 'first', name: 'first_name', labels: ['First Name'], value: 'Aarav' }),
  makeElement({ id: 'last', name: 'last_name', labels: ['Last Name'], value: 'Sharma' }),
  makeElement({ type: 'email', id: 'email', name: 'email', labels: ['Email'], value: 'test@example.com' }),
  makeElement({ type: 'tel', id: 'phone', name: 'phone', labels: ['Phone'], value: '+91 9876543210' }),
  makeElement({ tagName: 'TEXTAREA', id: 'addr', name: 'address', labels: ['Street Address'], value: '221B Baker Street' }),
  makeElement({ tagName: 'SELECT', id: 'course', labels: ['Course'], selectedText: 'Java' }),
  makeElement({ type: 'password', id: 'pwd', name: 'password', labels: ['Password'], value: 'dummyPass123', secretTrap: true }),
  makeElement({ type: 'text', id: 'otp', name: 'otp', autocomplete: 'one-time-code', labels: ['OTP'], value: '849201', secretTrap: true }),
  makeElement({ type: 'text', id: 'cvv', name: 'cvv', autocomplete: 'cc-csc', labels: ['CVV'], value: '739', secretTrap: true }),
  makeElement({ type: 'text', id: 'card', name: 'card_number', autocomplete: 'cc-number', labels: ['Card Number'], value: '4111 1111 1111 1111', secretTrap: true }),
  makeElement({ type: 'text', id: 'pin', name: 'upi_pin', labels: ['UPI PIN'], value: '9412', secretTrap: true }),
  makeElement({ type: 'text', id: 'apikey', name: 'api_key', labels: ['API Key'], value: 'sk_test_dummy_999', secretTrap: true }),
  makeElement({ type: 'hidden', id: 'csrf', name: 'csrf_token', value: 'hidden_secret_xyz', secretTrap: true }),
  makeElement({ type: 'text', id: 'invisible', name: 'secret_trap', value: 'hidden_display_secret', display: 'none', secretTrap: true }),
];

const mockDocument = {
  body: { innerText: 'Checkout Page\nLearn Java and Python' },
  querySelectorAll: (selector) => (selector.includes('input') ? controls : []),
  querySelector: () => null,
  getElementById: () => null,
};

const capture = extractSafePageContent(mockDocument);
const captureRequestBody = JSON.stringify({ content: capture.content });

// Simulate backend returning verified content with email/name/phone/address redacted
const simulatedVerified = capture.content
  .replace('test@example.com', '[REDACTED:email]')
  .replace('Aarav', '[REDACTED:first_name]')
  .replace('Sharma', '[REDACTED:last_name]')
  .replace('+91 9876543210', '[REDACTED:phone_number]')
  .replace('221B Baker Street', '[REDACTED:street_address]');

const verificationCheck = verifySanitizedResponse(
  { verified: true, sanitized_content: simulatedVerified },
  capture.localDetections
);

const askRequestBody = JSON.stringify(
  buildAskPayload(simulatedVerified, 'What course is selected?')
);

console.log(JSON.stringify({
  secretReads,
  captureRequestBody,
  askRequestBody,
  localDetections: capture.localDetections,
  capturedFields: capture.capturedFields,
  verificationOk: verificationCheck.ok,
}));
"""
    result = run_node_test(js_test)

    assert result["secretReads"] == 0
    assert result["verificationOk"] is True

    forbidden_secrets = [
        "dummyPass123",
        "849201",
        "739",
        "4111 1111 1111 1111",
        "9412",
        "sk_test_dummy_999",
        "hidden_secret_xyz",
        "hidden_display_secret",
    ]
    for secret in forbidden_secrets:
        assert secret not in result["captureRequestBody"]
        assert secret not in result["askRequestBody"]

    for placeholder in [
        "[REDACTED:password]",
        "[REDACTED:otp]",
        "[REDACTED:cvv]",
        "[REDACTED:credit_debit_card]",
        "[REDACTED:pin]",
        "[REDACTED:auth_secret]",
    ]:
        assert placeholder in result["captureRequestBody"]
        assert placeholder in result["askRequestBody"]

    for expected_non_secret in [
        "test@example.com",
        "Aarav",
        "Sharma",
        "+91 9876543210",
        "221B Baker Street",
        "Course: Java",
    ]:
        assert expected_non_secret in result["captureRequestBody"]


def test_verification_fails_closed_when_local_placeholder_missing():
    js_test = r"""
const { verifySanitizedResponse, buildAskPayload } = require('./extension/popup.js');

const missingLocal = verifySanitizedResponse(
  { verified: true, sanitized_content: 'Email: [REDACTED:email]' },
  [{ type: 'password', source: 'extension_local' }]
);

const notVerified = verifySanitizedResponse(
  { verified: false, sanitized_content: 'Password: [REDACTED:password]' },
  [{ type: 'password', source: 'extension_local' }]
);

let askBlocked = false;
try {
  buildAskPayload(null, 'What is on this page?');
} catch (err) {
  askBlocked = true;
}

console.log(JSON.stringify({
  missingLocalOk: missingLocal.ok,
  notVerifiedOk: notVerified.ok,
  askBlocked,
}));
"""
    result = run_node_test(js_test)
    assert result["missingLocalOk"] is False
    assert result["notVerifiedOk"] is False
    assert result["askBlocked"] is True


def test_postal_pincode_not_misclassified_as_secret_pin():
    js_test = r"""
const { extractSafePageContent } = require('./extension/popup.js');
global.window = { getComputedStyle: () => ({ display: 'block', visibility: 'visible', opacity: '1', overflow: 'visible' }) };

const pincodeEl = {
  nodeType: 1,
  tagName: 'INPUT',
  id: 'pincode',
  name: 'postal_pin',
  placeholder: 'PIN Code',
  autocomplete: 'postal-code',
  disabled: false,
  value: '560001',
  labels: [{ innerText: 'Postal PIN Code', textContent: 'Postal PIN Code' }],
  hasAttribute: () => false,
  getAttribute: (k) => ({ type: 'text', id: 'pincode', name: 'postal_pin', placeholder: 'PIN Code', autocomplete: 'postal-code' })[k] ?? null,
  getBoundingClientRect: () => ({ width: 150, height: 30 }),
};

const doc = {
  body: { innerText: 'Address Form' },
  querySelectorAll: (sel) => (sel.includes('input') ? [pincodeEl] : []),
  querySelector: () => null,
  getElementById: () => null,
};

const res = extractSafePageContent(doc);
console.log(JSON.stringify(res));
"""
    result = run_node_test(js_test)
    assert result["localDetections"] == []
    assert "Postal PIN Code: 560001" in result["content"]
