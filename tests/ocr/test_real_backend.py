"""Contract tests against Medha's REAL backend (handover/ocr-integration).

What each test really exercises:
  * test_policy_*        real backend.pii_policy (pure Python, always runs)
  * test_main_*          reads backend/main.py and backend/llm_client.py as text with `ast`
                         (no import, so no spaCy model needed) and checks the function names and
                         parameters that medha_adapter.py relies on
  * test_real_detector_* REAL detect_all_pii + REAL trained spaCy model. SKIPPED, with the reason
                         printed, unless backend.main imports (needs models/pii_ner/model-best,
                         spaCy 3.8.x, fastapi, requests)

A skipped test is NOT a pass: run `python -m pytest tests/ocr/test_real_backend.py -v -rs` and read
the skip reasons.
"""
import ast
import importlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"


# ------------------------------------------------------------------ real policy (always runs)
def test_policy_actions_match_adapter_constants():
    from ml.pii_detector.ocr import medha_adapter as adapter
    policy = importlib.import_module("backend.pii_policy")
    assert (adapter.REDACT, adapter.WARN, adapter.IGNORE) == (policy.REDACT, policy.WARN, policy.IGNORE)


@pytest.mark.parametrize("label,expected", [
    ("email", "redact"), ("phone_number", "redact"), ("street_address", "redact"),
    ("city", "warn"), ("date", "warn"), ("url", "warn"), ("company_name", "warn"),
    ("language", "ignore"),
    ("some_label_nobody_defined", "redact"),          # unknown -> REDACT
])
def test_policy_real_get_pii_action(label, expected):
    policy = importlib.import_module("backend.pii_policy")
    assert policy.get_pii_action(label) == expected


def test_adapter_with_real_policy_and_stub_detector():
    """Real policy + a stub detect(): REDACT kept, IGNORE dropped, WARN blocks, unknown kept."""
    from ml.pii_detector.ocr.medha_adapter import PolicyBlocked, make_ocr_pii_detector
    policy = importlib.import_module("backend.pii_policy")
    text = "mail a@b.co lang en x"

    def spans(*items):
        return lambda _text: [dict(type=t, start=s, end=e, source="stub") for t, s, e in items]

    detector = make_ocr_pii_detector(spans(("email", 5, 11), ("language", 17, 19),
                                           ("brand_new_label", 20, 21)), policy.get_pii_action)
    kept = detector(text)
    assert [(k["label"], k["start"], k["end"]) for k in kept] == [("email", 5, 11), ("brand_new_label", 20, 21)]
    assert {d["action"] for d in detector.last_detections} == {"redact", "ignore"}

    with pytest.raises(PolicyBlocked):
        make_ocr_pii_detector(spans(("city", 0, 4)), policy.get_pii_action)(text)


# ------------------------------------------------------------------ interface contract (no import)
def _functions(path):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    return {n.name: [a.arg for a in n.args.args] for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}


def test_main_exposes_what_the_adapter_calls():
    funcs = _functions(BACKEND / "main.py")
    assert funcs["detect_all_pii"] == ["text"]
    assert funcs["sanitize_and_verify"] == ["text"]


def test_llm_client_signature_matches_adapter_call():
    funcs = _functions(BACKEND / "llm_client.py")
    assert funcs["ask_ollama"] == ["question", "sanitized_page_content"]


# ------------------------------------------------------------------ real detector (skips if no model)
@pytest.fixture(scope="module")
def backend_main():
    try:
        return importlib.import_module("backend.main")
    except Exception as error:   # missing model dir, spaCy, fastapi, requests ...
        pytest.skip(f"backend.main not importable here: {type(error).__name__}: {error}")


def test_real_detector_offsets_and_policy(backend_main):
    from ml.pii_detector.ocr.medha_adapter import PolicyBlocked, make_ocr_pii_detector
    text = "Please write to alice.test@example.com about the order."
    raw = backend_main.detect_all_pii(text)
    emails = [s for s in raw if s["type"] == "email"]
    assert emails, f"real detector did not find the e-mail: {raw}"
    assert text[emails[0]["start"]:emails[0]["end"]] == "alice.test@example.com"
    try:
        kept = make_ocr_pii_detector()(text)
    except PolicyBlocked:
        pytest.skip("real model raised a WARN on this sentence; not an adapter failure")
    assert any(text[k["start"]:k["end"]] == "alice.test@example.com" for k in kept)


def test_real_final_gate_never_releases_the_email(backend_main):
    """Invariant only: the e-mail must either be masked or the gate must block."""
    from ml.pii_detector.ocr.medha_adapter import PolicyBlocked, final_text_gate
    text = "Contact alice.test@example.com for details."
    try:
        result = final_text_gate(text)
    except PolicyBlocked:
        return
    assert "alice.test@example.com" not in result.text
    assert result.changed


def test_real_gate_blocks_warn_label(backend_main):
    from ml.pii_detector.ocr.medha_adapter import PolicyBlocked, final_text_gate
    with pytest.raises(PolicyBlocked):
        final_text_gate("Should this ship to Bengaluru?")   # Medha's documented 422 case
