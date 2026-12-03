
from pathlib import Path

import re
import spacy
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ml.pii_detector.regex_detector import detect_pii


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "pii_ner" / "model-best"

if not MODEL_PATH.exists():
    raise RuntimeError(f"Model not found: {MODEL_PATH}")

nlp = spacy.load(MODEL_PATH)

app = FastAPI(title="Privacy-Preserving Browsing Agent")


class PageRequest(BaseModel):
    content: str = Field(max_length=1_000_000)


def merge_overlapping_detections(detections):
    """
    Merge genuinely overlapping detection spans.

    Regex labels take priority when a Regex and spaCy detection
    overlap. The merged range still covers the complete union
    of all overlapping spans.
    """

    if not detections:
        return []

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
        regex_items = [
            item for item in group
            if item["source"] == "regex"
        ]

        # Prefer the longest Regex detection's label.
        # If there is no Regex detection, use the longest span.
        if regex_items:
            selected = max(
                regex_items,
                key=lambda item: item["end"] - item["start"]
            )
        else:
            selected = max(
                group,
                key=lambda item: item["end"] - item["start"]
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


def detect_all_pii(text):
    detections = []

    for item in detect_pii(text):
        detections.append({
            "type": item["type"],
            "start": item["start"],
            "end": item["end"],
            "source": "regex"
        })

    doc = nlp(text)

    for entity in doc.ents:
        detections.append({
            "type": entity.label_,
            "start": entity.start_char,
            "end": entity.end_char,
            "source": "spacy"
        })

    return merge_overlapping_detections(detections)


def redact_pii(text, detections):
    redacted_text = text

    for item in sorted(
        detections,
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


def verify_sanitization(sanitized_text):
    verification_text = re.sub(
        r"\[REDACTED:[A-Za-z0-9_]+\]",
        lambda match: " " * len(match.group()),
        sanitized_text
    )

    remaining_pii = detect_all_pii(verification_text)

    return len(remaining_pii) == 0, remaining_pii


@app.get("/")
def home():
    return {
        "message": "Privacy Agent backend is running"
    }


@app.post("/api/capture")
def capture_page(request: PageRequest):
    try:
        detections = detect_all_pii(request.content)

        sanitized_content = redact_pii(
            request.content,
            detections
        )

        verified, remaining_pii = verify_sanitization(
            sanitized_content
        )

        if not verified:
            remaining_types = sorted({
                f"{item['type']} ({item['source']})"
                for item in remaining_pii
            })

            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Verification failed. Content blocked.",
                    "remaining_categories": remaining_types
                }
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
