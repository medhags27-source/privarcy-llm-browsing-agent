"""OCR pipeline + Medha's actual detector, policy and final gate (backend.main, backend.pii_policy).

OCR is faked (no EasyOCR needed). Everything else in these tests is the real backend code, so they
need the same spaCy model the backend loads at import. Cases that need a specific NER behaviour use
stand-in detections instead, so the suite does not depend on what the model happens to predict."""
import cv2
import numpy as np
import pytest

pytest.importorskip("spacy")
backend_main = pytest.importorskip("backend.main")
from backend.pii_policy import get_pii_action  # noqa: E402

from ml.pii_detector.ocr.medha_adapter import (  # noqa: E402
    PolicyBlocked, answer_from_image, final_text_gate, make_ocr_pii_detector)
from ml.pii_detector.ocr.ocr_pipeline import OCRPipeline  # noqa: E402

EMAIL, PHONE = "jane.doe@example.com", "9876543210"


def det(text, x, y, conf=0.95):
    w = 10 * len(text)
    return {"text": text, "confidence": conf,
            "bounding_box": [[x, y], [x + w, y], [x + w, y + 20], [x, y + 20]]}


def make_pipeline(detections):
    pipeline = OCRPipeline.__new__(OCRPipeline)

    def fake_ocr(path):
        image = cv2.imread(str(path))
        keep = []
        for d in detections:
            xs, ys = [p[0] for p in d["bounding_box"]], [p[1] for p in d["bounding_box"]]
            if not (image[min(ys):max(ys), min(xs):max(xs)] == 0).all():
                keep.append(d)
        return keep

    pipeline.extract_text = fake_ocr
    return pipeline


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "doc.png"
    cv2.imwrite(str(path), np.full((500, 900, 3), 235, np.uint8))
    return path


def page(*lines):
    return [det(t, 20, 20 + 40 * i) for i, t in enumerate(lines)]


NEUTRAL = ["Order summary", "Thank you for shopping", "Total amount due"]


# ---------------------------------------------------------------- adapter and policy
def test_real_detector_spans_keep_exact_offsets():
    text = f"Write to {EMAIL} or call {PHONE} today."
    spans = make_ocr_pii_detector()(text)
    found = {text[s["start"]:s["end"]]: s["label"] for s in spans}
    assert found[EMAIL] == "email" and found[PHONE] == "phone_number"


def test_warn_blocks_and_message_has_categories_not_text():
    detect = lambda t: [{"type": "city", "start": 0, "end": 6, "source": "spacy"}]
    with pytest.raises(PolicyBlocked, match="WARN.*city") as info:
        make_ocr_pii_detector(detect=detect)("Sydney is far")
    assert "Sydney" not in str(info.value)


def test_ignore_is_dropped_and_unknown_label_defaults_to_redact():
    detect = lambda t: [{"type": "language", "start": 0, "end": 7, "source": "spacy"},
                        {"type": "some_new_label", "start": 8, "end": 11, "source": "spacy"}]
    spans = make_ocr_pii_detector(detect=detect)("English abc")
    assert [s["label"] for s in spans] == ["some_new_label"] and get_pii_action("some_new_label") == "redact"


@pytest.mark.parametrize("bad", [
    {"type": "email", "start": 0, "end": 99, "source": "regex"},     # past the end
    {"type": "email", "start": 3, "end": 3, "source": "regex"},      # empty
    {"type": "email", "start": 2, "end": 3, "source": "regex"},      # whitespace only
    {"type": "", "start": 0, "end": 2, "source": "regex"},           # no label
    {"type": "email", "start": "0", "end": 2, "source": "regex"},    # wrong type
])
def test_malformed_or_unmappable_spans_fail_closed(bad):
    with pytest.raises(PolicyBlocked):
        make_ocr_pii_detector(detect=lambda t: [bad])("ab cd")


def test_detector_returning_none_fails_closed():
    with pytest.raises(PolicyBlocked):
        make_ocr_pii_detector(detect=lambda t: None)("x")


# ---------------------------------------------------------------- image + text, real backend
def test_email_and_phone_are_masked_in_image_and_text_and_gate_agrees(image, tmp_path):
    dets = page(*NEUTRAL, f"Email {EMAIL}", f"Mobile {PHONE}")
    out = tmp_path / "out.png"
    result = make_pipeline(dets).process_verified(image, out, pii_detector=make_ocr_pii_detector())
    text = result["sanitized_text"]
    assert EMAIL not in text and PHONE not in text and "Order summary" in text
    assert "[REDACTED:email]" in text and "[REDACTED:phone_number]" in text
    img = cv2.imread(str(out))
    for d in dets[-2:]:
        x1, y1 = d["bounding_box"][0]; x2, y2 = d["bounding_box"][2]
        assert (img[y1:y2, x1:x2] == 0).all()
    gate = final_text_gate(text)
    assert gate.text == text and not gate.changed


def test_email_split_over_two_ocr_segments_masks_both(image, tmp_path):
    dets = page(*NEUTRAL) + [det("jane.doe@", 20, 200), det("example.com", 230, 200)]
    out = tmp_path / "out.png"
    result = make_pipeline(dets).process_verified(image, out, pii_detector=make_ocr_pii_detector())
    assert "jane" not in result["sanitized_text"] and "example.com" not in result["sanitized_text"]
    img = cv2.imread(str(out))
    for d in dets[-2:]:
        x1, y1 = d["bounding_box"][0]; x2, y2 = d["bounding_box"][2]
        assert (img[y1:y2, x1:x2] == 0).all()


def test_warn_from_detector_blocks_the_page_and_writes_no_image(image, tmp_path):
    detect = lambda t: [{"type": "city", "start": 0, "end": 5, "source": "spacy"}]
    out = tmp_path / "out.png"
    with pytest.raises(PolicyBlocked, match="WARN"):
        make_pipeline(page(*NEUTRAL)).process_verified(
            image, out, pii_detector=make_ocr_pii_detector(detect=detect))
    assert not out.exists()


def test_uncertain_decorative_segment_is_unreadable_and_gate_accepts_it(image, tmp_path):
    dets = page(*NEUTRAL) + [det("Shop", 400, 300, conf=0.3)]
    result = make_pipeline(dets).process_verified(
        image, tmp_path / "out.png", pii_detector=make_ocr_pii_detector())
    assert "[UNREADABLE]" in result["sanitized_text"]
    gate = final_text_gate(result["sanitized_text"])
    assert "[REDACTED:unreadable]" in gate.text and not gate.changed


# ---------------------------------------------------------------- LLM gating
class Spy:
    def __init__(self): self.calls = []
    def __call__(self, **kw): self.calls.append(kw); return "ok"


def test_llm_receives_only_sanitized_text(image, tmp_path):
    spy, out = Spy(), tmp_path / "out.png"
    r = answer_from_image(make_pipeline(page(*NEUTRAL, f"Email {EMAIL}")), image,
                          f"Who is {EMAIL}?", out, ask=spy)
    assert r["verified"] and len(spy.calls) == 1 and out.exists()
    sent = spy.calls[0]
    assert EMAIL not in sent["sanitized_page_content"] and EMAIL not in sent["question"]
    assert "Order summary" in sent["sanitized_page_content"]


def test_llm_not_called_when_page_has_warn(image, tmp_path):
    spy, out = Spy(), tmp_path / "out.png"
    detect = lambda t: [{"type": "date", "start": 0, "end": 5, "source": "spacy"}]
    with pytest.raises(PolicyBlocked):
        answer_from_image(make_pipeline(page(*NEUTRAL)), image, "What is the total?", out, ask=spy,
                          pii_detector=make_ocr_pii_detector(detect=detect))
    assert spy.calls == [] and not out.exists()


def test_llm_not_called_and_image_deleted_when_final_gate_blocks(image, tmp_path):
    spy, out = Spy(), tmp_path / "out.png"

    def blocking_gate(text):
        raise backend_main.HTTPException(status_code=422, detail={"message": "Verification failed. Content blocked.",
                                                                  "remaining_categories": ["email (regex)"]})
    with pytest.raises(PolicyBlocked, match="422"):
        answer_from_image(make_pipeline(page(*NEUTRAL)), image, "Total?", out, ask=spy, sanitize=blocking_gate)
    assert spy.calls == [] and not out.exists()


def test_gate_that_changes_the_text_means_unverified(image, tmp_path):
    spy, out = Spy(), tmp_path / "out.png"
    with pytest.raises(PolicyBlocked, match="not verified"):
        answer_from_image(make_pipeline(page(*NEUTRAL)), image, "Total?", out, ask=spy,
                          sanitize=lambda t: (t + " [REDACTED:name]", []))
    assert spy.calls == [] and not out.exists()


def test_llm_failure_leaves_no_image_behind(image, tmp_path):
    out = tmp_path / "out.png"
    def boom(**kw): raise RuntimeError("Local LLM request failed.")
    with pytest.raises(RuntimeError):
        answer_from_image(make_pipeline(page(*NEUTRAL)), image, "Total?", out, ask=boom)
    assert not out.exists()
