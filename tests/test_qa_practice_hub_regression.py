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


def test_qa_practice_hub_multiframe_capture_and_no_false_otp():
    """
    Reproduces the real QA Practice Hub /script-practice structure:
    - Top frame: wrapping <label> around <select> containing "OTP Login",
      <textarea> with starter Python/Selenium script ("Alex", "alex@test.com"),
      and visible same-origin <iframe id="hub-frame">.
    - Child frame (#hub-frame): visible Text, Email, Password, Number inputs,
      plus a hidden OTP panel (#otp-login hidden) that must be skipped.
    """
    js_script = r"""
const {
  extractSafePageContent,
  mergeFrameCaptures,
  verifySanitizedResponse,
  buildAskPayload,
} = require('./extension/popup.js');

let passwordReads = 0;

function makeLabelNode(cleanText, embeddedControlText = '') {
  return {
    innerText: embeddedControlText ? `${cleanText} ${embeddedControlText}` : cleanText,
    textContent: embeddedControlText ? `${cleanText} ${embeddedControlText}` : cleanText,
    cloneNode() {
      return {
        textContent: cleanText,
        innerText: cleanText,
        querySelectorAll() {
          return [{ remove() {} }];
        },
      };
    },
    querySelectorAll() {
      return [];
    },
  };
}

function makeControl({
  tagName = 'INPUT',
  type = 'text',
  id = '',
  name = '',
  placeholder = '',
  autocomplete = '',
  ariaLabel = '',
  dataTestId = '',
  labels = [],
  value = '',
  selectedText = '',
  hiddenAttr = false,
  secretTrap = false,
}) {
  const attrs = {
    type: tagName === 'INPUT' ? type : null,
    id,
    name,
    placeholder,
    autocomplete,
    'aria-label': ariaLabel,
    'data-testid': dataTestId,
  };
  const el = {
    nodeType: 1,
    tagName,
    id,
    name,
    placeholder,
    autocomplete,
    disabled: false,
    labels,
    selectedOptions: tagName === 'SELECT' ? [{ textContent: selectedText, disabled: false }] : [],
    hasAttribute: (k) => (k === 'hidden' ? hiddenAttr : false),
    getAttribute: (k) => attrs[k] ?? null,
    getBoundingClientRect: () => (hiddenAttr ? { width: 0, height: 0 } : { width: 220, height: 34 }),
    parentElement: hiddenAttr ? { nodeType: 1, hasAttribute: (k) => k === 'hidden', getAttribute: () => null } : null,
    _style: { display: hiddenAttr ? 'none' : 'block', visibility: 'visible', opacity: '1', overflow: 'visible' },
  };
  if (secretTrap) {
    Object.defineProperty(el, 'value', {
      get() {
        passwordReads += 1;
        return value;
      },
    });
  } else {
    el.value = value;
  }
  return el;
}

global.window = {
  location: { origin: 'https://qapracticehub.com' },
  getComputedStyle: (el) => el._style || { display: 'block', visibility: 'visible', opacity: '1', overflow: 'visible' },
};
global.window.top = global.window;

// Frame 0: Top frame (/script-practice)
const sectionSelectLabel = makeLabelNode(
  'Practice section',
  'Overview Inputs Forms OTP Login Selection Buttons Tables Dynamic Changing Attributes Alerts Advanced Shopping Practice Lab'
);
const sectionSelect = makeControl({
  tagName: 'SELECT',
  id: 'tryit-section',
  dataTestId: 'tryit-section',
  labels: [sectionSelectLabel],
  selectedText: 'Inputs',
});
const starterTextarea = makeControl({
  tagName: 'TEXTAREA',
  id: 'tryit-code',
  dataTestId: 'tryit-code',
  labels: [makeLabelNode('Your Automation Script')],
  value: 'driver.find_element(By.ID, "text-input").send_keys("Alex")\ndriver.find_element(By.ID, "email-input").send_keys("alex@test.com")',
});
const hubIframe = {
  nodeType: 1,
  tagName: 'IFRAME',
  id: 'hub-frame',
  contentDocument: { body: {} },
  hasAttribute: () => false,
  getAttribute: (k) => (k === 'src' ? 'index.html?embed=1#inputs' : null),
  getBoundingClientRect: () => ({ width: 600, height: 400 }),
  _style: { display: 'block', visibility: 'visible', opacity: '1', overflow: 'visible' },
};

const topDoc = {
  body: { innerText: 'QA Practice Hub\nTry it Yourself\nPython · Java · C# · Playwright · Robot\n← Back' },
  querySelectorAll: (sel) => {
    if (sel.includes('iframe')) return [hubIframe];
    if (sel.includes('input')) return [sectionSelect, starterTextarea];
    return [];
  },
  querySelector: () => null,
  getElementById: () => null,
};

// Frame 1: #hub-frame (Inputs panel visible, OTP panel hidden)
const textInput = makeControl({
  type: 'text',
  id: 'text-input',
  name: 'textInput',
  placeholder: 'Enter your name',
  dataTestId: 'text-input',
  labels: [makeLabelNode('Text Input')],
  value: 'John Smith',
});
const emailInput = makeControl({
  type: 'email',
  id: 'email-input',
  name: 'email',
  placeholder: 'you@example.com',
  dataTestId: 'email-input',
  labels: [makeLabelNode('Email Input')],
  value: 'test@example.com',
});
const passwordInput = makeControl({
  type: 'password',
  id: 'password-input',
  name: 'password',
  dataTestId: 'password-input',
  labels: [makeLabelNode('Password Input')],
  value: 'dummyPass123',
  secretTrap: true,
});
const numberInput = makeControl({
  type: 'number',
  id: 'number-input',
  name: 'quantity',
  dataTestId: 'number-input',
  labels: [makeLabelNode('Number Input')],
  value: '3',
});
const hiddenOtpInput = makeControl({
  type: 'text',
  id: 'otp-digit-1',
  autocomplete: 'one-time-code',
  ariaLabel: 'OTP digit 1',
  hiddenAttr: true,
  value: '849201',
  secretTrap: true,
});

const frameDoc = {
  body: { innerText: 'Text Inputs\nPractice typing, clearing, and validating input fields.' },
  querySelectorAll: (sel) => {
    if (sel.includes('iframe')) return [];
    if (sel.includes('input')) return [textInput, emailInput, passwordInput, numberInput, hiddenOtpInput];
    return [];
  },
  querySelector: () => null,
  getElementById: () => null,
};

const topCapture = extractSafePageContent(topDoc);
const frameCapture = extractSafePageContent(frameDoc);
const merged = mergeFrameCaptures([
  { frameId: 0, result: topCapture },
  { frameId: 1, result: frameCapture },
]);

console.log(JSON.stringify({
  passwordReads,
  merged,
  outboundCaptureBody: JSON.stringify({ content: merged.content }),
}));
"""
    res = run_node(js_script)
    merged = res["merged"]
    outbound_body = res["outboundCaptureBody"]

    # 1. Password never accessed or transmitted
    assert res["passwordReads"] == 0
    assert "dummyPass123" not in outbound_body
    assert "849201" not in outbound_body
    assert "[REDACTED:password]" in outbound_body

    # 2. Dropdown wrapping <label> resolved cleanly without OTP false positive
    local_types = [d["type"] for d in merged["localDetections"]]
    assert local_types == ["password"]
    assert "otp" not in local_types

    # 3. Standard <input> fields + select + textarea all captured cleanly
    captured_labels = {(f["label"], f["fieldType"]) for f in merged["capturedFields"]}
    assert ("Practice section", "select") in captured_labels
    assert ("Your Automation Script", "textarea") in captured_labels
    assert ("Text Input", "text") in captured_labels
    assert ("Email Input", "email") in captured_labels
    assert ("Password Input", "password") in captured_labels
    assert ("Number Input", "number") in captured_labels

    # 4. Coverage accurately complete
    assert merged["coverage"]["status"] == "complete"
    assert merged["coverage"]["framesCaptured"] == 2
    assert merged["coverage"]["missedSameOriginIframes"] == 0

    # 5. Send actual outbound payload to FastAPI /api/capture
    cap_resp = client.post("/api/capture", json=json.loads(outbound_body))
    assert cap_resp.status_code == 200
    cap_data = cap_resp.json()
    assert cap_data["verified"] is True
    sanitized = cap_data["sanitized_content"]

    assert "test@example.com" not in sanitized
    assert "alex@test.com" not in sanitized
    assert "[REDACTED:first_name]" not in sanitized
    assert "[REDACTED:last_name]" not in sanitized
    assert not any(
        d["type"] in {"first_name", "last_name", "full_name", "person_name"}
        for d in cap_data["detections"]
    )
    assert "[REDACTED:email]" in sanitized
    assert "[REDACTED:password]" in sanitized
    assert "Number Input: 3" in sanitized
    assert "Practice section: Inputs" in sanitized
    assert "Python · Java · C# · Playwright · Robot" in sanitized


def test_genuine_visible_otp_input_is_still_protected_locally():
    js_script = r"""
const { extractSafePageContent } = require('./extension/popup.js');
global.window = {
  location: { origin: 'https://qapracticehub.com' },
  getComputedStyle: () => ({ display: 'block', visibility: 'visible', opacity: '1', overflow: 'visible' }),
};

let otpReads = 0;
const otpEl = {
  nodeType: 1,
  tagName: 'INPUT',
  id: 'otp-digit-1',
  name: 'otp1',
  autocomplete: 'one-time-code',
  disabled: false,
  labels: [],
  hasAttribute: () => false,
  getAttribute: (k) => ({
    type: 'text',
    id: 'otp-digit-1',
    name: 'otp1',
    autocomplete: 'one-time-code',
    'aria-label': 'OTP digit 1',
    'data-testid': 'otp-digit-1',
  })[k] ?? null,
  getBoundingClientRect: () => ({ width: 42, height: 42 }),
};
Object.defineProperty(otpEl, 'value', {
  get() {
    otpReads += 1;
    return '849201';
  },
});

const doc = {
  body: { innerText: 'OTP Login Form' },
  querySelectorAll: (sel) => (sel.includes('input') ? [otpEl] : []),
  querySelector: () => null,
  getElementById: () => null,
};

const res = extractSafePageContent(doc);
console.log(JSON.stringify({ otpReads, res }));
"""
    out = run_node(js_script)
    assert out["otpReads"] == 0
    assert "849201" not in out["res"]["content"]
    assert "[REDACTED:otp]" in out["res"]["content"]
    assert out["res"]["localDetections"][0]["type"] == "otp"


def test_coverage_integrity_reports_partial_and_incomplete_accurately():
    js_script = r"""
const {
  extractSafePageContent,
  mergeFrameCaptures,
  verifySanitizedResponse,
} = require('./extension/popup.js');

global.window = {
  location: { origin: 'https://qapracticehub.com' },
  getComputedStyle: () => ({ display: 'block', visibility: 'visible', opacity: '1', overflow: 'visible' }),
};

const crossOriginFrame = {
  nodeType: 1,
  tagName: 'IFRAME',
  id: 'ad-frame',
  contentDocument: null,
  hasAttribute: () => false,
  getAttribute: () => 'https://ads.example.net/banner',
  getBoundingClientRect: () => ({ width: 300, height: 250 }),
};

const sameOriginFrame = {
  nodeType: 1,
  tagName: 'IFRAME',
  id: 'hub-frame',
  contentDocument: { body: {} },
  hasAttribute: () => false,
  getAttribute: () => 'index.html?embed=1#inputs',
  getBoundingClientRect: () => ({ width: 600, height: 400 }),
};

const docWithCrossOrigin = {
  body: { innerText: 'Page text' },
  querySelectorAll: (sel) => (sel.includes('iframe') ? [crossOriginFrame] : []),
  querySelector: () => null,
  getElementById: () => null,
};

const docWithSameOrigin = {
  body: { innerText: 'Page text' },
  querySelectorAll: (sel) => (sel.includes('iframe') ? [sameOriginFrame] : []),
  querySelector: () => null,
  getElementById: () => null,
};

const partial = mergeFrameCaptures([
  { frameId: 0, result: extractSafePageContent(docWithCrossOrigin) },
]);

const incompleteMissedFrame = mergeFrameCaptures([
  { frameId: 0, result: extractSafePageContent(docWithSameOrigin) },
]);

const incompleteFrameError = mergeFrameCaptures([
  { frameId: 0, result: extractSafePageContent(docWithCrossOrigin) },
  { frameId: 1, error: { message: 'Frame detached' } },
]);

const verifyPartial = verifySanitizedResponse(
  { verified: true, sanitized_content: 'Page text' },
  [],
  partial.coverage
);
const verifyIncomplete = verifySanitizedResponse(
  { verified: true, sanitized_content: 'Page text' },
  [],
  incompleteMissedFrame.coverage
);

console.log(JSON.stringify({
  partialStatus: partial.coverage.status,
  incompleteMissedStatus: incompleteMissedFrame.coverage.status,
  incompleteErrorStatus: incompleteFrameError.coverage.status,
  verifyPartialOk: verifyPartial.ok,
  verifyIncompleteOk: verifyIncomplete.ok,
}));
"""
    out = run_node(js_script)
    assert out["partialStatus"] == "partial"
    assert out["verifyPartialOk"] is True
    assert out["incompleteMissedStatus"] == "incomplete"
    assert out["incompleteErrorStatus"] == "incomplete"
    assert out["verifyIncompleteOk"] is False
