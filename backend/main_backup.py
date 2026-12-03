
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

    regex_spans = [
        (item["start"], item["end"])
        for item in detections
        if item["source"] == "regex"
    ]

    final_detections = [
        item for item in detections
        if item["source"] == "regex"
        or not any(
            item["start"] < end and item["end"] > start
            for start, end in regex_spans
        )
    ]

    return sorted(
        final_detections,
        key=lambda item: (item["start"], item["end"])
    )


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
