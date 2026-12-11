
from pathlib import Path
import re
from typing import Literal

import spacy
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from ml.pii_detector.regex_detector import detect_pii
from ml.pii_detector.address_guard import apply_guard
from ml.pii_detector.context_guard import apply_context_guard

from backend.pii_policy import (
    REDACT,
    WARN,
    IGNORE,
    get_pii_action,
    requires_masking,
)

from backend.llm_client import ask_ollama
from ocr.ocr_engine import ImageValidationError
from ocr.verification import run_ocr_redaction_pipeline


# --------------------------------------------------
# PATHS AND MODEL INITIALIZATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "pii_ner" / "model-best"

if not MODEL_PATH.exists():
    raise RuntimeError(f"Model not found: {MODEL_PATH}")

nlp = spacy.load(MODEL_PATH)

app = FastAPI(title="Privacy-Preserving Browsing Agent")


# --------------------------------------------------
# REQUEST MODELS
# --------------------------------------------------

class PageRequest(BaseModel):
    content: str = Field(max_length=1_000_000)


class AskRequest(BaseModel):
    content: str = Field(min_length=1, max_length=1_000_000)
    question: str = Field(min_length=1, max_length=10_000)
    source_type: Literal["webpage", "ocr"] = "webpage"


# --------------------------------------------------
# NAVIGATION FALSE-POSITIVE FILTER
# --------------------------------------------------

NAVIGATION_LABELS = {
    "back",
    "go back",
    "previous",
    "next",
    "continue",
    "home",
    "menu",
    "close",
    "cancel",
    "submit",
    "← back",
    "back →",
    "← previous",
    "next →",
    "←",
    "→",
    "‹",
    "›",
}

REDACTED_PLACEHOLDER_PATTERN = re.compile(r"\[REDACTED:[A-Za-z0-9_]+\]")

REGEX_LABEL_MAP = {
    "EMAIL": "email",
    "PHONE": "phone_number",
    "CREDIT_CARD": "credit_debit_card",
    "CVV": "cvv",
    "CARD_EXPIRY": "card_expiry",
    "AADHAAR": "aadhaar",
}

NAME_SCOPE_EXCLUDED_CATEGORIES = frozenset({
    "first_name",
    "last_name",
    "full_name",
    "person_name",
})

_JAVA_PROGRAMMING_CUES = re.compile(
    r"\b(?:python|javascript|typescript|selenium|playwright|cypress|"
    r"ruby|kotlin|swift|golang|php|sql|html|css|spring|maven|gradle|"
    r"jdk|jvm|jre|programming|coding|developer|software|course|courses|"
    r"tutorial|framework|automation|testing|qa|api|backend|frontend|"
    r"language|script|code|ide|oop|oops|collections)\b"
    r"|(?<![A-Za-z0-9])(?:c\+\+|c#)(?![A-Za-z0-9])",
    re.IGNORECASE,
)

_JAVA_LOCATION_OR_PERSON_CUES = re.compile(
    r"\b(?:city|town|village|island|province|state|country|indonesia|"
    r"jakarta|address|street|road|shipping|billing|delivery|postal|"
    r"zip|pincode|live\s+in|located\s+in|from\s+java|to\s+java|"
    r"first\s*name|last\s*name|full\s*name)\b",
    re.IGNORECASE,
)

_DATA_UNIT_CUES = re.compile(
    r"(?:\d[\d,.]*\s*$|size|file|storage|memory|ram|disk|download|upload|"
    r"kilobytes?|megabytes?|gigabytes?|terabytes?)",
    re.IGNORECASE,
)

_PAYMENT_BRAND_CUES = re.compile(
    r"\b(?:payment|pay\s+with|card|credit|debit|checkout|billing|"
    r"accepted|method|cvv|expiry|compliance|dispute)\b|"
    r"\b\d{4}[-\s]?\d{4,6}[-\s]?\d{4,5}\b",
    re.IGNORECASE,
)


def is_navigation_false_positive(text, detection):
    """
    Filter obvious navigation text only when it is
    incorrectly classified as company_name by spaCy.

    Regex detections and other PII labels are untouched.
    """

    if detection["source"] != "spacy":
        return False

    if detection["type"].strip().lower() != "company_name":
        return False

    detected_text = text[
        detection["start"]:detection["end"]
    ]

    normalized_text = re.sub(
        r"^[\W_]+|[\W_]+$",
        "",
        detected_text.lower(),
        flags=re.UNICODE
    ).strip()

    return (
        detected_text.strip().lower() in NAVIGATION_LABELS
        or normalized_text in NAVIGATION_LABELS
    )


def is_programming_java_false_positive(text, detection):
    """
    Filter spaCy false positives on 'Java' only when surrounding text
    clearly indicates a programming context and not a location/person field.
    """

    if detection["source"] != "spacy":
        return False

    label = detection["type"].strip().lower()
    if label not in {
        "city",
        "state",
        "country",
        "first_name",
        "last_name",
        "company_name",
    }:
        return False

    detected_text = text[detection["start"]:detection["end"]].strip().lower()
    if detected_text != "java":
        return False

    line_start = text.rfind("\n", 0, detection["start"])
    line_start = 0 if line_start == -1 else line_start + 1
    line_end = text.find("\n", detection["end"])
    line_end = len(text) if line_end == -1 else line_end
    line_text = text[line_start:line_end]

    # Preserve protection whenever location, address, or person-name cues appear.
    if _JAVA_LOCATION_OR_PERSON_CUES.search(line_text):
        return False

    window_start = max(0, detection["start"] - 150)
    window_end = min(len(text), detection["end"] + 150)
    context = text[window_start:window_end]

    if _JAVA_LOCATION_OR_PERSON_CUES.search(context):
        return False

    return bool(_JAVA_PROGRAMMING_CUES.search(context))


def is_degenerate_spacy_false_positive(text, detection):
    """
    Filter narrow, verifiable spaCy false positives such as punctuation-only
    API keys, multi-word prose tagged as http_cookie, data-size units tagged
    as state, or payment network names tagged as locations in payment context.
    """

    if detection["source"] != "spacy":
        return False

    start = detection["start"]
    end = detection["end"]
    label = detection["type"].strip().lower()
    span_text = text[start:end].strip()

    # Pure punctuation/arrow symbols without alphanumeric characters are never PII entities.
    if not span_text or not re.search(r"[A-Za-z0-9]", span_text, flags=re.UNICODE):
        return True

    if label in {"api_key", "http_cookie"}:
        if len(span_text) < 4 or not re.search(r"[A-Za-z0-9]", span_text):
            return True
        if len(span_text.split()) >= 3 and "=" not in span_text:
            return True

    # ISO 9362 SWIFT/BIC codes are strictly 8 or 11 alphanumeric characters.
    if label == "swift_bic":
        compact = re.sub(r"[^A-Za-z0-9]", "", span_text)
        if len(compact) < 8:
            return True

    if label == "state" and span_text.lower() in {"kb", "mb", "gb", "tb"}:
        prefix = text[max(0, start - 20):start]
        window = text[max(0, start - 40):min(len(text), end + 40)]
        if re.search(r"\d[\d,.]*\s*$", prefix) or _DATA_UNIT_CUES.search(window):
            return True

    if (
        label in {"city", "state", "country", "county"}
        and span_text.lower()
        in {"mastercard", "visa", "rupay", "amex", "american express", "paypal", "jcb", "unionpay"}
    ):
        line_start = text.rfind("\n", 0, start)
        line_start = 0 if line_start == -1 else line_start + 1
        line_end = text.find("\n", end)
        line_end = len(text) if line_end == -1 else line_end
        line_text = text[line_start:line_end]

        if re.search(
            r"\b(?:city|state|country|county|address|live\s+in|shipping\s+to)\b",
            line_text,
            re.IGNORECASE,
        ):
            return False

        window = text[max(0, start - 80):min(len(text), end + 80)]
        if _PAYMENT_BRAND_CUES.search(window):
            return True

    return False


# --------------------------------------------------
# DETECTION MERGING
# --------------------------------------------------

def merge_overlapping_detections(detections):
    """
    Merge overlapping detections.

    Privacy priority:
        WARN > REDACT > IGNORE

    Regex is used as a tie-breaker.
    """

    if not detections:
        return []

    action_priority = {
        WARN: 3,
        REDACT: 2,
        IGNORE: 1
    }

    sorted_detections = sorted(
        detections,
        key=lambda item: (item["start"], item["end"])
    )

    groups = []
    current_group = [sorted_detections[0]]
    current_end = sorted_detections[0]["end"]

    for item in sorted_detections[1:]:
        if item["start"] < current_end:
            current_group.append(item)
            current_end = max(current_end, item["end"])
        else:
            groups.append(current_group)
            current_group = [item]
            current_end = item["end"]

    groups.append(current_group)

    merged_detections = []

    for group in groups:
        selected = max(
            group,
            key=lambda item: (
                action_priority.get(
                    get_pii_action(item["type"]),
                    3
                ),
                item["end"] - item["start"],
                item["source"] == "regex"
            )
        )

        sources = sorted({
            item["source"] for item in group
        })

        merged_detections.append({
            "type": selected["type"],
            "start": min(item["start"] for item in group),
            "end": max(item["end"] for item in group),
            "source": "+".join(sources)
        })

    return merged_detections


# --------------------------------------------------
# HYBRID PII DETECTION
# --------------------------------------------------

def detect_all_pii(text):
    # Mask existing [REDACTED:...] placeholders with equal-length spaces so
    # local secret placeholders and prior redactions retain exact offsets
    # and cannot be re-flagged or corrupted by regex/spaCy.
    scan_text = REDACTED_PLACEHOLDER_PATTERN.sub(
        lambda match: " " * len(match.group()),
        text,
    )

    detections = []

    # 1. REGEX DETECTION (normalized to canonical PII_POLICY labels)

    for item in detect_pii(scan_text):
        raw_type = item["type"].strip()
        normalized_type = REGEX_LABEL_MAP.get(
            raw_type.upper(),
            raw_type.lower(),
        )
        detections.append({
            "type": normalized_type,
            "start": item["start"],
            "end": item["end"],
            "source": "regex"
        })

    # 2. SPACY NER DETECTION

    doc = nlp(scan_text)

    spacy_detections = []

    for entity in doc.ents:
        spacy_detections.append({
            "type": entity.label_,
            "start": entity.start_char,
            "end": entity.end_char,
            "source": "spacy"
        })

    # 3. REMOVE NARROW CONTEXTUAL FALSE POSITIVES (spaCy only)

    spacy_detections = [
        item
        for item in spacy_detections
        if not (
            is_navigation_false_positive(scan_text, item)
            or is_programming_java_false_positive(scan_text, item)
            or is_degenerate_spacy_false_positive(scan_text, item)
        )
    ]

    spacy_detections = apply_context_guard(scan_text, spacy_detections)

    # 4. ADDRESS GUARD

    kept_spacy, rejected_spacy = apply_guard(
        scan_text,
        spacy_detections
    )

    # Protect authoritative regex PII spans (cards, emails, phones, Aadhaar) from
    # being overwritten by overlapping spaCy misclassifications (e.g. 'Mastercard 5555' -> county,
    # 'hasan@lab.dev' -> url).
    authoritative_ranges = [
        (d["start"], d["end"], d["type"])
        for d in detections
        if d["type"] in {
            "credit_debit_card",
            "cvv",
            "card_expiry",
            "email",
            "phone_number",
            "aadhaar",
        }
    ]
    if authoritative_ranges:
        kept_spacy = [
            item for item in kept_spacy
            if not any(
                item["type"] != auth_type
                and item["start"] < a_end
                and item["end"] > a_start
                for a_start, a_end, auth_type in authoritative_ranges
            )
        ]

    detections.extend(kept_spacy)

    # 5. MERGE REGEX + FILTERED SPACY

    return merge_overlapping_detections(detections)


# --------------------------------------------------
# WARNING DETAILS
# --------------------------------------------------

def build_warning_details(text, warning_items):
    """
    Build review information for warning detections.
    Detected text is returned only to the local extension.
    """

    warning_details = []

    for item in warning_items:
        start = item["start"]
        end = item["end"]

        if (
            not isinstance(start, int)
            or not isinstance(end, int)
            or start < 0
            or end <= start
            or end > len(text)
        ):
            raise ValueError("Invalid warning detection span")

        warning_details.append({
            "type": item["type"],
            "text": text[start:end],
            "start": start,
            "end": end,
            "source": item["source"],
            "action": get_pii_action(item["type"])
        })

    return warning_details


# --------------------------------------------------
# REDACTION
# --------------------------------------------------

def redact_pii(text, detections):
    redacted_text = text

    redaction_items = [
        item for item in detections
        if requires_masking(item["type"])
    ]

    # Validate all redaction spans.

    for item in redaction_items:
        start = item["start"]
        end = item["end"]

        if (
            not isinstance(start, int)
            or not isinstance(end, int)
            or start < 0
            or end <= start
            or end > len(text)
        ):
            raise ValueError("Invalid PII detection span")

    # Replace from right to left to preserve offsets.

    for item in sorted(
        redaction_items,
        key=lambda item: item["start"],
        reverse=True
    ):
        start = item["start"]
        end = item["end"]

        redacted_text = (
            redacted_text[:start]
            + f"[REDACTED:{item['type']}]"
            + redacted_text[end:]
        )

    return redacted_text


# --------------------------------------------------
# SANITIZATION VERIFICATION
# --------------------------------------------------

def verify_sanitization(sanitized_text):
    verification_text = re.sub(
        r"\[REDACTED:[A-Za-z0-9_]+\]",
        lambda match: " " * len(match.group()),
        sanitized_text
    )

    remaining_pii = detect_all_pii(verification_text)

    blocking_pii = [
        item for item in remaining_pii
        if get_pii_action(item["type"]) != IGNORE
    ]

    return len(blocking_pii) == 0, blocking_pii


# --------------------------------------------------
# COMMON PRIVACY PIPELINE
# --------------------------------------------------

def sanitize_and_verify(text, exclude_names: bool = True):
    """
    Detect, apply policy, mask (REDACT + unresolved WARN), and verify.

    Only verified sanitized content (zero remaining REDACT or WARN detections)
    is released; any residual REDACT or WARN blocks fail-closed with HTTP 422.
    For webpage/text scope (`exclude_names=True`), name categories
    (first_name, last_name, full_name, person_name) are excluded from redaction
    and verification blocks without weakening shared OCR behavior.
    """

    detections = detect_all_pii(text)
    if exclude_names:
        detections = [
            item for item in detections
            if item["type"].strip().lower() not in NAME_SCOPE_EXCLUDED_CATEGORIES
        ]

    sanitized_text = redact_pii(text, detections)

    verified, remaining_pii = verify_sanitization(sanitized_text)
    if exclude_names and not verified:
        remaining_pii = [
            item for item in remaining_pii
            if item["type"].strip().lower() not in NAME_SCOPE_EXCLUDED_CATEGORIES
        ]
        verified = len(remaining_pii) == 0

    if not verified:
        remaining_categories = sorted({
            f"{item['type']} ({item['source']})"
            for item in remaining_pii
        })
        remaining_warn_items = [
            item for item in remaining_pii
            if get_pii_action(item["type"]) == WARN
        ]

        detail = {
            "message": "Verification failed. Content blocked.",
            "remaining_categories": remaining_categories,
        }
        if remaining_warn_items:
            detail["message"] = (
                "Content blocked. Unmasked WARN-category PII remained after verification."
            )
            detail["warning_categories"] = sorted({
                item["type"] for item in remaining_warn_items
            })
            detail["warning_detections"] = build_warning_details(
                sanitized_text,
                remaining_warn_items,
            )
            detail["redacted_categories"] = sorted({
                item["type"]
                for item in detections
                if get_pii_action(item["type"]) == REDACT
            })

        raise HTTPException(
            status_code=422,
            detail=detail,
        )

    return sanitized_text, detections


# --------------------------------------------------
# HOME ROUTE
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Privacy Agent backend is running"
    }


# --------------------------------------------------
# CAPTURE ROUTE
# --------------------------------------------------

@app.post("/api/capture")
def capture_page(request: PageRequest):
    try:
        sanitized_content, detections = sanitize_and_verify(
            request.content
        )

        return {
            "status": "success",
            "verified": True,
            "sanitized_content": sanitized_content,
            "detections": detections,
            "total_detected": len(detections)
        }

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="PII processing failed. Content was blocked."
        )


# --------------------------------------------------
# LLM ASK ROUTE
# --------------------------------------------------

@app.post("/api/ask")
def ask_page(request: AskRequest):
    try:
        # Step 1: Sanitize webpage content.

        sanitized_content, content_detections = (
            sanitize_and_verify(
                request.content,
                exclude_names=(request.source_type != "ocr"),
            )
        )

        # Step 2: Sanitize the user's question too.

        sanitized_question, question_detections = (
            sanitize_and_verify(
                request.question,
                exclude_names=(request.source_type != "ocr"),
            )
        )

        # Step 3: Only verified sanitized strings reach Ollama.

        answer = ask_ollama(
            question=sanitized_question,
            sanitized_page_content=sanitized_content
        )

        return {
            "status": "success",
            "verified": True,
            "answer": answer,
            "sanitized_question": sanitized_question,
            "content_detections": len(content_detections),
            "question_detections": len(question_detections),
            "content_source": request.source_type,
            "llm_provider": "ollama",
            "llm_model": "qwen3:4b"
        }

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="LLM processing failed. Content was blocked."
        )


# --------------------------------------------------
# OCR REDACTION ROUTE
# --------------------------------------------------

_OCR_BLOCK_MESSAGES = {
    "Needs Review": "OCR content blocked. Contextual review is required.",
    "Blocked": "OCR content blocked. Sensitive PII region could not be mapped safely.",
    "Partial": "OCR verification incomplete. Confidence threshold not met.",
    "Not Verified": "OCR verification failed. Content was blocked.",
}


@app.post("/api/ocr/redact")
def redact_ocr_image(file: UploadFile = File(...)):
    try:
        image_bytes = file.file.read()
        result = run_ocr_redaction_pipeline(
            image_bytes=image_bytes,
            filename=file.filename,
            content_type=file.content_type,
            detect_fn=detect_all_pii,
            redact_fn=redact_pii,
            verify_fn=verify_sanitization,
        )

        if not (result["verified"] and result["llm_allowed"]):
            status_label = result["verification_status"]
            raise HTTPException(
                status_code=422,
                detail={
                    "message": _OCR_BLOCK_MESSAGES.get(
                        status_label,
                        "OCR content blocked by privacy policy.",
                    ),
                    "verification_status": status_label,
                    "verified": False,
                    "llm_allowed": False,
                    "warning_categories": result["warning_categories"],
                    "redacted_categories": result["redacted_categories"],
                    "residual_redact_categories": result["residual_redact_categories"],
                    "residual_warn_categories": result["residual_warn_categories"],
                    "masked_box_count": result["masked_box_count"],
                    "pixel_verification_passed": result["pixel_verification_passed"],
                    "reasons": result["reasons"],
                    "detector_name": result["detector_name"],
                },
            )

        return {
            "status": "success",
            "verification_status": result["verification_status"],
            "verified": True,
            "llm_allowed": True,
            "redacted_image_base64": result["redacted_image_base64"],
            "redacted_image_mime": result["redacted_image_mime"],
            "sanitized_text": result["sanitized_text"],
            "detections": result["detections"],
            "warning_categories": result["warning_categories"],
            "redacted_categories": result["redacted_categories"],
            "residual_redact_categories": result["residual_redact_categories"],
            "residual_warn_categories": result["residual_warn_categories"],
            "masked_box_count": result["masked_box_count"],
            "pixel_verification_passed": result["pixel_verification_passed"],
            "reasons": result["reasons"],
            "detector_name": result["detector_name"],
            "first_pass_segment_count": result["first_pass_segment_count"],
            "second_pass_segment_count": result["second_pass_segment_count"],
        }

    except ImageValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc))

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="OCR processing failed. Image was blocked.",
        )
