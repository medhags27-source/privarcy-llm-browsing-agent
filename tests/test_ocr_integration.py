import base64
import io
import json
from pathlib import Path
import subprocess
import tempfile

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from backend import main
from ocr.bbox_mapper import map_detections_to_bboxes
from ocr.config import MAX_IMAGE_BYTES
from ocr.image_redactor import redact_image
from ocr.text_reconstruction import reconstruct_text, validate_offset_mappings
from ocr.verification import verify_redacted_image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
client = TestClient(main.app)


def _load_font(size: int = 26, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        (r"C:\Windows\Fonts\verdanab.ttf", r"C:\Windows\Fonts\arialbd.ttf")
        if bold
        else (r"C:\Windows\Fonts\verdana.ttf", r"C:\Windows\Fonts\arial.ttf")
    )
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _make_png_bytes(lines: list[str], width: int = 1050, line_step: int = 68) -> bytes:
    height = max(240, 100 + len(lines) * line_step)
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _load_font(26)
    y = 48
    for line in lines:
        draw.text((48, y), line, fill=(0, 0, 0), font=font)
        y += line_step
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_two_column_png_bytes(rows: list[tuple[str, str]], width: int = 1000, line_step: int = 92) -> bytes:
    height = max(640, 90 + len(rows) * line_step)
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    label_font = _load_font(22, bold=True)
    value_font = _load_font(26, bold=False)
    y = 48
    for label, value in rows:
        draw.text((55, y), label, fill=(40, 45, 65), font=label_font)
        draw.text((340, y), value, fill=(10, 15, 25), font=value_font)
        y += line_step
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _run_node(script: str) -> dict:
    completed = subprocess.run(
        ["node", "-e", script],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(completed.stdout.strip())


def test_text_reconstruction_preserves_exact_offsets():
    segments = [
        {"segment_index": 0, "text": "Email:", "bbox": [[10, 10], [80, 10], [80, 35], [10, 35]], "rect": [10, 10, 80, 35], "confidence": 0.98},
        {"segment_index": 1, "text": "user@example.com", "bbox": [[90, 10], [290, 10], [290, 35], [90, 35]], "rect": [90, 10, 290, 35], "confidence": 0.99},
        {"segment_index": 2, "text": "Language: English", "bbox": [[10, 60], [220, 60], [220, 85], [10, 85]], "rect": [10, 60, 220, 85], "confidence": 0.95},
    ]
    text, mappings = reconstruct_text(segments)
    validate_offset_mappings(text, mappings)
    assert text == "Email: user@example.com\nLanguage: English"


def test_ocr_redact_endpoint_end_to_end_with_production_detector_and_temp_cleanup():
    before_dirs = {p.name for p in Path(tempfile.gettempdir()).glob("privacy_ocr_*")}

    png_bytes = _make_two_column_png_bytes([
        ("Document Type:", "Public Profile Summary"),
        ("Invoice No:", "INV-2025-12-04"),
        ("Status:", "Paid"),
        ("Email:", "user12@example.com"),
        ("Currency:", "INR"),
        ("Postcode:", "560001"),
    ])
    resp = client.post(
        "/api/ocr/redact",
        files={"file": ("synthetic_invoice.png", png_bytes, "image/png")},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()

    assert data["status"] == "success"
    assert data["verification_status"] == "Verified"
    assert data["verified"] is True
    assert data["llm_allowed"] is True
    assert data["pixel_verification_passed"] is True
    assert data["residual_redact_categories"] == []
    assert data["residual_warn_categories"] == []
    assert data["masked_box_count"] >= 3

    # Redacted image must decode as a valid PNG differing from input
    redacted_bytes = base64.b64decode(data["redacted_image_base64"])
    assert redacted_bytes != png_bytes
    with Image.open(io.BytesIO(redacted_bytes)) as img:
        assert img.format == "PNG"

    # Latest production detector catches INV-2025-12-04 as unique_id and redacts all raw PII
    sanitized = data["sanitized_text"]
    assert "[REDACTED:unique_id]" in sanitized
    assert "[REDACTED:email]" in sanitized
    assert "[REDACTED:postcode]" in sanitized
    for secret in ("INV-2025-12-04", "user12@example.com", "560001"):
        assert secret not in sanitized

    # Detection metadata must never expose raw PII values
    for det in data["detections"]:
        assert "text" not in det

    # Temporary processing directory must be cleaned up automatically
    after_dirs = {p.name for p in Path(tempfile.gettempdir()).glob("privacy_ocr_*")}
    assert after_dirs == before_dirs


def test_ocr_upload_validation_errors():
    resp_empty = client.post(
        "/api/ocr/redact",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert resp_empty.status_code == 400

    resp_corrupt = client.post(
        "/api/ocr/redact",
        files={"file": ("bad.png", b"not-a-real-png", "image/png")},
    )
    assert resp_corrupt.status_code == 400

    resp_ext = client.post(
        "/api/ocr/redact",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert resp_ext.status_code == 415

    oversized = b"x" * (MAX_IMAGE_BYTES + 1)
    resp_big = client.post(
        "/api/ocr/redact",
        files={"file": ("huge.png", oversized, "image/png")},
    )
    assert resp_big.status_code == 413


def test_ocr_redact_fails_closed_on_warn_and_blank_images(monkeypatch):
    # Images with WARN entities mask BOTH REDACT and WARN spans; when clean on pass 2, release Verified.
    warn_img = _make_png_bytes([
        "Company: Acme Technologies Pvt Ltd",
        "City: Bengaluru",
        "Email: aarav.test@example.com",
    ])
    resp_masked = client.post(
        "/api/ocr/redact",
        files={"file": ("warn_doc.png", warn_img, "image/png")},
    )
    assert resp_masked.status_code == 200
    ok_data = resp_masked.json()
    assert ok_data["verification_status"] == "Verified"
    assert ok_data["verified"] is True
    assert ok_data["llm_allowed"] is True
    assert ok_data["residual_warn_categories"] == []
    assert "Bengaluru" not in ok_data["sanitized_text"]
    assert "Acme Technologies" not in ok_data["sanitized_text"]
    assert "aarav.test@example.com" not in ok_data["sanitized_text"]

    # Residual WARN remaining readable after masking still blocks release fail-closed (422 Needs Review).
    def skip_warn_mask(image_path, mapped_detections, output_path, **kwargs):
        only_redact = [det for det in mapped_detections if det.get("action") == main.REDACT]
        return redact_image(image_path, only_redact, output_path, **kwargs)

    monkeypatch.setattr("ocr.verification.redact_image", skip_warn_mask)
    resp_warn = client.post(
        "/api/ocr/redact",
        files={"file": ("warn_unmasked.png", warn_img, "image/png")},
    )
    assert resp_warn.status_code == 422
    detail = resp_warn.json()["detail"]
    assert detail["verification_status"] == "Needs Review"
    assert detail["verified"] is False
    assert detail["llm_allowed"] is False
    assert "sanitized_text" not in detail
    assert "redacted_image_base64" not in detail
    assert detail["residual_warn_categories"] != []

    blank = Image.new("RGB", (320, 180), color=(255, 255, 255))
    buf = io.BytesIO()
    blank.save(buf, format="PNG")
    resp_blank = client.post(
        "/api/ocr/redact",
        files={"file": ("blank.png", buf.getvalue(), "image/png")},
    )
    assert resp_blank.status_code == 422
    blank_detail = resp_blank.json()["detail"]
    assert blank_detail["verified"] is False
    assert blank_detail["llm_allowed"] is False
    assert blank_detail["verification_status"] == "Not Verified"


def test_ocr_low_confidence_and_unmapped_pii_fail_closed(tmp_path):
    dummy_img = tmp_path / "low_conf.png"
    Image.new("RGB", (500, 140), color=(255, 255, 255)).save(dummy_img)

    text = "Email: user12@example.com"
    low_conf_segments = [
        {"segment_index": 0, "text": "Email:", "start": 0, "end": 6, "bbox": [[10, 10], [80, 10], [80, 35], [10, 35]], "rect": [10, 10, 80, 35], "confidence": 0.96},
        {"segment_index": 1, "text": "user12@example.com", "start": 7, "end": 25, "bbox": [[90, 10], [340, 10], [340, 35], [90, 35]], "rect": [90, 10, 340, 35], "confidence": 0.12},
    ]
    dets = [{"type": "email", "start": 7, "end": 25, "source": "regex", "action": "redact"}]
    mapped = map_detections_to_bboxes(text, dets, low_conf_segments, min_confidence=0.35)
    assert mapped[0]["low_confidence"] is True

    out_path = tmp_path / "out.png"
    red_res = redact_image(dummy_img, mapped, output_path=out_path, mode="black")
    ver_low = verify_redacted_image(
        redacted_image_path=out_path,
        first_pass_segments=low_conf_segments,
        mapped_detections=mapped,
        redaction_result=red_res,
        detect_fn=main.detect_all_pii,
        redact_fn=main.redact_pii,
        verify_fn=main.verify_sanitization,
        first_pass_bundle={"normalized_text": text, "normalization_audit": [], "field_issues": []},
        first_pass_detections=dets,
        min_confidence=0.35,
    )
    assert ver_low["verified"] is False
    assert ver_low["llm_allowed"] is False
    assert ver_low["sanitized_text"] is None
    assert ver_low["status"] == "Not Verified"

    # Unmapped PII (empty matching segments) must produce Blocked
    unmapped = map_detections_to_bboxes(text, dets, low_conf_segments[:1], min_confidence=0.35)
    assert unmapped[0]["mapping_status"] == "uncertain"
    ver_unmapped = verify_redacted_image(
        redacted_image_path=out_path,
        first_pass_segments=low_conf_segments[:1],
        mapped_detections=unmapped,
        redaction_result={"masked_rects": [], "mode": "black"},
        detect_fn=main.detect_all_pii,
        redact_fn=main.redact_pii,
        verify_fn=main.verify_sanitization,
        first_pass_bundle={"normalized_text": text, "normalization_audit": [], "field_issues": []},
        first_pass_detections=dets,
        min_confidence=0.35,
    )
    assert ver_unmapped["status"] == "Blocked"
    assert ver_unmapped["verified"] is False
    assert ver_unmapped["llm_allowed"] is False


def test_verified_ocr_content_reaches_ask_while_unverified_ocr_blocks_llm(monkeypatch):
    sent_to_ollama = []

    def fake_ask_ollama(**kwargs):
        sent_to_ollama.append(kwargs)
        return "Document summary from sanitized OCR."

    monkeypatch.setattr(main, "ask_ollama", fake_ask_ollama)

    png_bytes = _make_png_bytes([
        "Document Type: Language Notice",
        "Email: aarav.test@example.com",
        "Language: English",
    ])
    ocr_resp = client.post(
        "/api/ocr/redact",
        files={"file": ("notice.png", png_bytes, "image/png")},
    )
    assert ocr_resp.status_code == 200
    ocr_data = ocr_resp.json()
    assert ocr_data["verified"] is True

    # 1. Verified sanitized OCR content + clean question -> Ollama receives redacted text only
    ask_resp = client.post(
        "/api/ask",
        json={
            "content": ocr_data["sanitized_text"],
            "question": "What language is shown?",
            "source_type": "ocr",
        },
    )
    assert ask_resp.status_code == 200
    ask_data = ask_resp.json()
    assert ask_data["content_source"] == "ocr"
    assert len(sent_to_ollama) == 1
    assert "aarav.test@example.com" not in sent_to_ollama[0]["sanitized_page_content"]
    assert "[REDACTED:email]" in sent_to_ollama[0]["sanitized_page_content"]

    # 2. WARN question on OCR content is also sanitized before Ollama (or blocked if residual remains)
    warn_q_resp = client.post(
        "/api/ask",
        json={
            "content": ocr_data["sanitized_text"],
            "question": "Should this be sent to Bengaluru?",
            "source_type": "ocr",
        },
    )
    assert warn_q_resp.status_code == 200
    assert "Bengaluru" not in sent_to_ollama[-1]["question"]
    assert "[REDACTED:city]" in sent_to_ollama[-1]["question"]

    # 3. Raw unredacted OCR text with WARN is masked before Ollama, while residual verification failure blocks 422
    raw_warn_resp = client.post(
        "/api/ask",
        json={
            "content": "City: Bengaluru\nEmail: aarav.test@example.com",
            "question": "What fields are listed?",
            "source_type": "ocr",
        },
    )
    assert raw_warn_resp.status_code == 200
    assert "Bengaluru" not in sent_to_ollama[-1]["sanitized_page_content"]
    assert "aarav.test@example.com" not in sent_to_ollama[-1]["sanitized_page_content"]

    calls_before = len(sent_to_ollama)
    monkeypatch.setattr(
        main,
        "verify_sanitization",
        lambda txt: (False, [{"type": "city", "start": 0, "end": 4, "source": "spacy"}]),
    )
    blocked_resp = client.post(
        "/api/ask",
        json={
            "content": "City: Bengaluru",
            "question": "What city?",
            "source_type": "ocr",
        },
    )
    assert blocked_resp.status_code == 422
    assert len(sent_to_ollama) == calls_before


def test_extension_ocr_helpers_and_manifest_security():
    script = r"""
const fs = require('fs');
const { verifyOcrRedactResponse, buildAskPayload } = require('./extension/popup.js');

const okCheck = verifyOcrRedactResponse({
  verified: true,
  llm_allowed: true,
  verification_status: 'Verified',
  sanitized_text: 'Email: [REDACTED:email]',
  redacted_image_base64: 'iVBORw0KGgo=',
});
const badCheck = verifyOcrRedactResponse({
  verified: false,
  llm_allowed: false,
  verification_status: 'Needs Review',
  sanitized_text: null,
  redacted_image_base64: null,
});
const ocrPayload = buildAskPayload('Email: [REDACTED:email]', 'What email status?', 'ocr');
const webPayload = buildAskPayload('Page body', 'Summarize');
const popupHtml = fs.readFileSync('./extension/popup.html', 'utf8');
const manifest = JSON.parse(fs.readFileSync('./extension/manifest.json', 'utf8'));

console.log(JSON.stringify({
  okCheck,
  badCheck,
  ocrPayload,
  webPayload,
  hasUploadInput: popupHtml.includes('id="ocrFileInput"'),
  hasScreenshotBtn: popupHtml.includes('id="ocrScreenshotButton"'),
  hasPreviewImg: popupHtml.includes('id="ocrRedactedPreview"'),
  manifest,
}));
"""
    res = _run_node(script)
    assert res["okCheck"] == {"ok": True}
    assert res["badCheck"]["ok"] is False
    assert res["ocrPayload"] == {
        "content": "Email: [REDACTED:email]",
        "question": "What email status?",
        "source_type": "ocr",
    }
    assert res["webPayload"] == {"content": "Page body", "question": "Summarize"}
    assert res["hasUploadInput"] is True
    assert res["hasScreenshotBtn"] is True
    assert res["hasPreviewImg"] is True
    assert res["manifest"]["manifest_version"] == 3
    assert set(res["manifest"]["permissions"]) == {"activeTab", "scripting"}
    assert res["manifest"]["host_permissions"] == [
        "http://127.0.0.1:8001/*",
        "http://localhost:8001/*",
    ]


def _make_two_column_invoice_png_bytes(
    *,
    vendor_name: str | None = None,
    city_name: str | None = None,
) -> bytes:
    """Render a realistic two-column Bill To / Ship To invoice PNG for OCR regression."""
    img = Image.new("RGB", (1500, 1020), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    title_font = _load_font(40, bold=True)
    header_font = _load_font(28, bold=True)
    body_font = _load_font(26, bold=False)

    if vendor_name:
        draw.text((80, 40), vendor_name, fill=(15, 23, 42), font=title_font)
        draw.text((80, 92), "Online Store", fill=(71, 85, 105), font=body_font)
    else:
        draw.text((80, 40), "Invoice Summary", fill=(15, 23, 42), font=title_font)
    draw.text((1200, 50), "INVOICE", fill=(15, 23, 42), font=title_font)

    draw.text((80, 160), "Invoice ID: INV-2025-12-04", fill=(15, 23, 42), font=body_font)
    draw.text((80, 208), "Date: 04 Dec 2025", fill=(15, 23, 42), font=body_font)

    # Side-by-side Bill To / Ship To cards matching the live invoice layout.
    draw.text((80, 285), "Bill To:", fill=(15, 23, 42), font=header_font)
    draw.text((80, 335), "Name: Rahul Sharma", fill=(15, 23, 42), font=body_font)
    draw.text((80, 380), "Email: rahul@example.com", fill=(15, 23, 42), font=body_font)
    draw.text((80, 425), "Phone: +91-9876543210", fill=(15, 23, 42), font=body_font)
    bill_address = (
        f"Address: 42, MG Road, {city_name} 560064"
        if city_name
        else "Address: 42, MG Road, 560064"
    )
    draw.text((80, 470), bill_address, fill=(15, 23, 42), font=body_font)

    draw.text((920, 285), "Ship To:", fill=(15, 23, 42), font=header_font)
    draw.text((920, 335), "Rahul Sharma", fill=(15, 23, 42), font=body_font)
    draw.text((920, 380), "42, MG Road", fill=(15, 23, 42), font=body_font)
    ship_last_line = f"{city_name} 560064" if city_name else "560064"
    draw.text((920, 425), ship_last_line, fill=(15, 23, 42), font=body_font)

    # Line items and tax totals (GST 684 should never become cvv).
    draw.text((80, 585), "Item", fill=(15, 23, 42), font=header_font)
    draw.text((1040, 585), "Price", fill=(15, 23, 42), font=header_font)
    draw.text((1320, 585), "Total", fill=(15, 23, 42), font=header_font)
    draw.text((80, 645), "Wireless Headphones", fill=(15, 23, 42), font=body_font)
    draw.text((1060, 645), "2,999", fill=(15, 23, 42), font=body_font)
    draw.text((1340, 645), "2,999", fill=(15, 23, 42), font=body_font)
    draw.text((920, 785), "Subtotal:", fill=(15, 23, 42), font=body_font)
    draw.text((1340, 785), "3,798", fill=(15, 23, 42), font=body_font)
    draw.text((920, 840), "GST (18%):", fill=(15, 23, 42), font=body_font)
    draw.text((1340, 840), "? 684", fill=(15, 23, 42), font=body_font)
    draw.text((920, 900), "Total:", fill=(15, 23, 42), font=header_font)
    draw.text((1320, 900), "? 4,482", fill=(15, 23, 42), font=header_font)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_context_guard_splits_location_postcode_and_filters_gst_tax_cvv():
    tax_detections = main.detect_all_pii("Subtotal: 3,798\nGST (18%): ? 684\nTotal: ? 4,482")
    assert all(det["type"] != "cvv" for det in tax_detections)

    cvv_text = "CVV: 684"
    genuine_cvv = main.detect_all_pii(cvv_text)
    assert any(det["type"] == "cvv" and "684" in cvv_text[det["start"]:det["end"]] for det in genuine_cvv)

    loc_text = "Bengaluru 560064"
    split_loc = main.detect_all_pii(loc_text)
    by_text = {(loc_text[det["start"]:det["end"]], det["type"]) for det in split_loc}
    assert ("Bengaluru", "city") in by_text
    assert ("560064", "postcode") in by_text


def test_two_column_invoice_ocr_redacts_both_sections_and_reaches_verified(monkeypatch):
    png_bytes = _make_two_column_invoice_png_bytes(vendor_name=None, city_name=None)
    resp = client.post(
        "/api/ocr/redact",
        files={"file": ("two_col_invoice_clean.png", png_bytes, "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["verified"] is True
    assert body["llm_allowed"] is True
    assert body["verification_status"] == "Verified"
    assert body["residual_redact_categories"] == []
    assert body["residual_warn_categories"] == []
    assert "cvv" not in body["redacted_categories"]
    for expected in ("unique_id", "email", "phone_number", "postcode", "street_address"):
        assert expected in body["redacted_categories"]

    sanitized = body["sanitized_text"]
    for leaked in ("Rahul", "Sharma", "rahul@example.com", "9876543210", "560064", "INV-2025-12-04", "MG Road"):
        assert leaked not in sanitized
    assert "Wireless Headphones" in sanitized
    assert "684" in sanitized

    monkeypatch.setattr(main, "ask_ollama", lambda **kwargs: "Two-column OCR summary OK")
    ask_resp = client.post(
        "/api/ask",
        json={
            "content": sanitized,
            "question": "What item and GST amount appear on this invoice?",
            "source_type": "ocr",
        },
    )
    assert ask_resp.status_code == 200
    assert ask_resp.json()["answer"] == "Two-column OCR summary OK"


def test_two_column_invoice_with_city_and_company_masks_warn_and_reaches_verified(monkeypatch):
    png_bytes = _make_two_column_invoice_png_bytes(
        vendor_name="TechMart",
        city_name="Bengaluru",
    )
    resp = client.post(
        "/api/ocr/redact",
        files={"file": ("two_col_invoice_warn.png", png_bytes, "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["verified"] is True
    assert body["llm_allowed"] is True
    assert body["verification_status"] == "Verified"
    assert body["residual_redact_categories"] == []
    assert body["residual_warn_categories"] == []
    assert "cvv" not in body["redacted_categories"]
    assert "postcode" in body["redacted_categories"]
    assert "city" in body["warning_categories"]
    assert "company_name" in body["warning_categories"]

    sanitized = body["sanitized_text"]
    for hidden in ("TechMart", "Bengaluru", "Rahul", "Sharma", "rahul@example.com", "9876543210", "560064", "INV-2025-12-04"):
        assert hidden not in sanitized
    assert "[REDACTED:company_name]" in sanitized
    assert "[REDACTED:city]" in sanitized

    sent = []

    def fake_ollama(**kwargs):
        sent.append(kwargs)
        return "Invoice summary verified"

    monkeypatch.setattr(main, "ask_ollama", fake_ollama)
    ask_resp = client.post(
        "/api/ask",
        json={
            "content": sanitized,
            "question": "What items and total appear on this invoice?",
            "source_type": "ocr",
        },
    )
    assert ask_resp.status_code == 200
    assert len(sent) == 1
    assert "TechMart" not in sent[0]["sanitized_page_content"]
    assert "Bengaluru" not in sent[0]["sanitized_page_content"]
    assert "Wireless Headphones" in sent[0]["sanitized_page_content"]


def test_unmapped_warn_ocr_span_blocks_release_and_forged_approval_cannot_bypass(tmp_path, monkeypatch):
    # 1. Missing bbox / unmapped WARN OCR span MUST block release fail-closed.
    dummy_img = tmp_path / "unmapped_warn.png"
    Image.new("RGB", (400, 120), color=(255, 255, 255)).save(dummy_img)
    text = "City: Bengaluru"
    segs = [
        {"segment_index": 0, "text": "City:", "start": 0, "end": 5, "bbox": [[10, 10], [70, 10], [70, 35], [10, 35]], "rect": [10, 10, 70, 35], "confidence": 0.99},
    ]
    dets = [{"type": "city", "start": 6, "end": 15, "source": "spacy", "action": "warn"}]
    mapped = map_detections_to_bboxes(text, dets, segs, min_confidence=0.35)
    assert mapped[0]["mapping_status"] == "uncertain"

    out_path = tmp_path / "out.png"
    red_res = redact_image(dummy_img, mapped, out_path)
    ver = verify_redacted_image(
        redacted_image_path=out_path,
        first_pass_segments=segs,
        mapped_detections=mapped,
        redaction_result=red_res,
        detect_fn=main.detect_all_pii,
        redact_fn=main.redact_pii,
        verify_fn=main.verify_sanitization,
        first_pass_bundle={"normalized_text": text, "normalization_audit": [], "field_issues": []},
        first_pass_detections=dets,
    )
    assert ver["verified"] is False
    assert ver["llm_allowed"] is False
    assert ver["status"] == "Blocked"

    # 2. Forged client approval flags cannot bypass backend verification gate.
    llm_calls = []
    monkeypatch.setattr(main, "ask_ollama", lambda **kw: llm_calls.append(kw))
    monkeypatch.setattr(
        main,
        "verify_sanitization",
        lambda txt: (False, [{"type": "city", "start": 0, "end": 4, "source": "spacy"}]),
    )

    forged_cap = client.post(
        "/api/capture",
        json={"content": "City: Bengaluru", "verified": True, "llm_allowed": True, "approved": True, "skip_warn": True},
    )
    assert forged_cap.status_code == 422

    forged_ask = client.post(
        "/api/ask",
        json={"content": "City: Bengaluru", "question": "Summarize.", "verified": True, "llm_allowed": True, "approved": True},
    )
    assert forged_ask.status_code == 422
    assert llm_calls == []


def test_unmasked_residual_pii_blocks_ocr_verification_and_llm(monkeypatch):
    png_bytes = _make_two_column_invoice_png_bytes(vendor_name=None, city_name=None)

    def partial_skip_redact(image_path, mapped_detections, output_path, **kwargs):
        filtered = [
            det for det in mapped_detections if det.get("type") not in {"postcode", "last_name", "person_name"}
        ]
        return redact_image(image_path, filtered, output_path, **kwargs)

    monkeypatch.setattr("ocr.verification.redact_image", partial_skip_redact)
    resp = client.post(
        "/api/ocr/redact",
        files={"file": ("two_col_partial_skip.png", png_bytes, "image/png")},
    )
    assert resp.status_code == 422
    detail = resp.json()["detail"]
    assert detail["verified"] is False
    assert detail["llm_allowed"] is False
    assert detail["verification_status"] == "Not Verified"
    assert detail["residual_redact_categories"] != []


def test_playground_identity_document_heading_and_multimask_artifact_regression(monkeypatch):
    # Positive & negative checks for structural heading name guard
    clean_heading_dets = main.detect_all_pii("SYNTHETIC IDENTITY DOCUMENT\nFull Name: Aarav Sharma")
    assert [d for d in clean_heading_dets if d["start"] < 27] == []
    assert any(d["type"] == "full_name" for d in clean_heading_dets)

    genuine_name_dets = main.detect_all_pii("Identity Document Holder: Aarav Sharma")
    assert any(
        "Aarav" in "Identity Document Holder: Aarav Sharma"[d["start"]:d["end"]]
        or "Sharma" in "Identity Document Holder: Aarav Sharma"[d["start"]:d["end"]]
        for d in genuine_name_dets
    )

    # Real low-confidence text outside black masks must NOT be ignored by _is_mask_edge_artifact
    from ocr.verification import _is_mask_edge_artifact
    masks = [[310, 141, 498, 184], [310, 202, 638, 248]]
    assert _is_mask_edge_artifact(
        {"rect": [298, 98, 587, 300], "text": "E", "confidence": 0.12},
        masks,
        pixel_passed=True,
        mode="black",
    ) is True
    assert _is_mask_edge_artifact(
        {"rect": [40, 260, 180, 290], "text": "E", "confidence": 0.12},
        masks,
        pixel_passed=True,
        mode="black",
    ) is False

    identity_img = Path(r"C:\Users\medha\Desktop\privacy-llm-ocr-playground\input_images\identity_document.png")
    if identity_img.exists():
        resp = client.post(
            "/api/ocr/redact",
            files={"file": ("identity_document.png", identity_img.read_bytes(), "image/png")},
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["verification_status"] == "Verified"
        assert data["verified"] is True
        assert data["llm_allowed"] is True
        assert data["pixel_verification_passed"] is True
        assert data["residual_redact_categories"] == []
        assert data["residual_warn_categories"] == []
        for cat in ("aadhaar", "date_of_birth", "email", "full_name", "phone_number", "postcode", "street_address"):
            assert cat in data["redacted_categories"]
        for leaked in ("Aarav", "Sharma", "aarav.test@example.com", "9000000000", "15/08/2001", "0000 0000 0000", "42 Example", "560001"):
            assert leaked not in data["sanitized_text"]

        sent = []
        monkeypatch.setattr(main, "ask_ollama", lambda **kw: sent.append(kw) or "Identity doc verified")
        ask_resp = client.post(
            "/api/ask",
            json={"content": data["sanitized_text"], "question": "What document type is this?", "source_type": "ocr"},
        )
        assert ask_resp.status_code == 200
        assert len(sent) == 1
        assert "SYNTHETIC IDENTITY DOCUMENT" in sent[0]["sanitized_page_content"]
        assert "Aarav" not in sent[0]["sanitized_page_content"]


def test_spaced_indian_phone_and_ocr_test_id_card_sample():
    # Spaced 5+5 Indian mobile format must redact all 10 digits without leaving trailing 00000
    dets = main.detect_all_pii("Phone: +91 90000 00000")
    assert any(
        d["type"] == "phone_number" and "Phone: +91 90000 00000"[d["start"]:d["end"]] == "+91 90000 00000"
        for d in dets
    )
    san, _ = main.sanitize_and_verify("Phone: +91 90000 00000")
    assert san == "Phone: [REDACTED:phone_number]"

    sample_id = Path(r"C:\Users\medha\Downloads\OCR Test ID Card Sample.png")
    if sample_id.exists():
        resp = client.post(
            "/api/ocr/redact",
            files={"file": (sample_id.name, sample_id.read_bytes(), "image/png")},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["verification_status"] == "Verified"
        assert body["verified"] is True
        assert body["llm_allowed"] is True
        assert body["residual_redact_categories"] == []
        assert body["residual_warn_categories"] == []
        assert "city" in body["warning_categories"]
        for cat in ("aadhaar", "date_of_birth", "email", "person_name", "phone_number", "street_address"):
            assert cat in body["redacted_categories"]
        assert "Sample City" not in body["sanitized_text"]
        assert "90000" not in body["sanitized_text"]

