"""Glue between the OCR pipeline and Medha's detector, PII policy and final text gate.

Nothing in Medha's modules is changed or re-implemented here. This file only:

  make_ocr_pii_detector()  adapts backend.main.detect_all_pii to the callable that
                           OCRPipeline.process_verified expects, and enforces backend.pii_policy:
                             REDACT -> returned (the OCR pipeline masks the image and text)
                             WARN   -> block the page (never silently allowed)
                             IGNORE -> dropped (never masked on its own)
                             unknown labels -> REDACT (the policy's own default)
  final_text_gate()        runs the exact outgoing text through backend.main.sanitize_and_verify
  answer_from_image()      OCR -> detect -> mask -> verify -> final gate -> LLM, and calls the LLM
                           only when every gate has passed

Every failure raises PolicyBlocked (a ValueError, like the pipeline's own blocks), so callers fail
closed. Error messages carry categories and counts only, never the detected text.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

REDACT, WARN, IGNORE = "redact", "warn", "ignore"   # same strings as backend.pii_policy


class PolicyBlocked(ValueError):
    """Content must not be released (WARN present, unmappable span, gate or verification failure)."""


def _backend():
    import importlib
    return importlib.import_module("backend.main"), importlib.import_module("backend.pii_policy")


# ----------------------------------------------------------------------------- detector adapter
def make_ocr_pii_detector(detect=None, get_action=None):
    """Return a detector for OCRPipeline.process_verified(pii_detector=...).

    `detect` and `get_action` default to backend.main.detect_all_pii and
    backend.pii_policy.get_pii_action; pass stand-ins in tests. The returned callable keeps the
    full, unfiltered detections of its last call in `.last_detections` (type, start, end, source,
    action) for reports."""
    if detect is None or get_action is None:
        main, policy = _backend()
        detect = detect or main.detect_all_pii
        get_action = get_action or policy.get_pii_action

    def detector(text):
        spans = detect(text)
        if spans is None:
            raise PolicyBlocked("PII detector returned no response")

        kept, warn_labels, record = [], set(), []
        for span in spans:
            start, end, label = span.get("start"), span.get("end"), span.get("type")
            if (isinstance(start, bool) or isinstance(end, bool)
                    or not isinstance(start, int) or not isinstance(end, int)
                    or not isinstance(label, str) or not label.strip()):
                raise PolicyBlocked("Detector returned a malformed span")
            if not 0 <= start < end <= len(text) or not text[start:end].strip():
                raise PolicyBlocked("Detector span does not map to text: refusing to guess")

            action = get_action(label)
            record.append({"type": label, "start": start, "end": end,
                           "source": span.get("source"), "action": action})
            if action == WARN:
                warn_labels.add(label)
            elif action == REDACT:
                kept.append({"start": start, "end": end, "label": label})
            elif action != IGNORE:                      # an unknown action must never pass silently
                raise PolicyBlocked(f"Unknown policy action: {action!r}")

        detector.last_detections = record
        if warn_labels:
            raise PolicyBlocked("WARN: contextual review required for categories: "
                                + ", ".join(sorted(warn_labels)))
        return kept

    detector.last_detections = []
    return detector


# ----------------------------------------------------------------------------- final text gate
@dataclass
class GateResult:
    text: str                      # the exact string that may go to the LLM
    changed: bool                  # True if the gate redacted anything the OCR pipeline had not
    detections: list = field(default_factory=list)


def final_text_gate(text, sanitize=None):
    """Pass the exact outgoing text through backend.main.sanitize_and_verify.

    "[UNREADABLE]" is rewritten to the backend's placeholder form first, so the gate masks it
    instead of scanning it as prose. The returned text is the string that must be sent."""
    if sanitize is None:
        sanitize = _backend()[0].sanitize_and_verify
    candidate = text.replace("[UNREADABLE]", "[REDACTED:unreadable]")
    try:
        sanitized, detections = sanitize(candidate)
    except Exception as error:                          # HTTPException 422/500 or anything else
        detail = getattr(error, "detail", None)
        info = ""
        if isinstance(detail, dict):
            parts = [str(detail.get("message", ""))]
            for key in ("warning_categories", "remaining_categories"):
                if detail.get(key):
                    parts.append(f"{key}={detail[key]}")
            info = " ".join(p for p in parts if p)
        raise PolicyBlocked(f"Final gate blocked ({getattr(error, 'status_code', type(error).__name__)}). "
                            f"{info}".strip()) from error
    return GateResult(sanitized, sanitized != candidate, detections)


# ----------------------------------------------------------------------------- end to end
def answer_from_image(pipeline, image_path, question, output_path, ask=None, sanitize=None,
                      pii_detector=None, **pipeline_kwargs):
    """OCR -> detect -> mask -> verify -> final gate -> local LLM.

    The LLM is called only when (1) the image pipeline verified, (2) the outgoing page text passed
    the final gate unchanged, and (3) the question passed the gate. The redacted image is deleted
    on any failure after it was written, so an unverified image never survives a blocked run."""
    output_path = Path(output_path)
    try:
        result = pipeline.process_verified(
            image_path, output_path,
            pii_detector=pii_detector or make_ocr_pii_detector(), **pipeline_kwargs)

        page = final_text_gate(result["sanitized_text"], sanitize)
        if page.changed:
            # The text scan found PII the image pass did not mask: the image is not verified.
            raise PolicyBlocked("Final gate found additional PII; image and text not verified")
        asked = final_text_gate(question, sanitize)

        if ask is None:
            from importlib import import_module
            ask = import_module("backend.llm_client").ask_ollama
        answer = ask(question=asked.text, sanitized_page_content=page.text)
    except BaseException:
        if output_path.exists():
            os.remove(output_path)
        raise

    return {"verified": True, "answer": answer, "sanitized_text": page.text,
            "sanitized_question": asked.text, "redacted_image_path": str(output_path),
            "pii_count": result["pii_count"],
            "low_confidence_segment_count": result.get("low_confidence_segment_count", 0),
            "masked_segments": result.get("masked_segments", [])}
