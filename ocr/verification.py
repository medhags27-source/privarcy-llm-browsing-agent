"""Second-pass OCR verification and production-gated OCR redaction pipeline.

Uses temporary directories exclusively for uploaded image processing so no
uploaded screenshots or redacted copies persist on disk, and reuses the live
production detector (`detect_all_pii`), redactor (`redact_pii`), and
verifier (`verify_sanitization`) from `backend.main`.
"""

import base64
from pathlib import Path
import re
import tempfile
from typing import Any, Callable

from backend.pii_policy import REDACT, WARN, get_pii_action
from ocr.bbox_mapper import map_detections_to_bboxes
from ocr.config import DEFAULT_PADDING_PX, MIN_CONFIDENCE
from ocr.image_redactor import redact_image, verify_pixel_masking
from ocr.ocr_context import normalize_numeric_ocr_fields, refine_ocr_detections
from ocr.ocr_engine import extract_text, validate_image_bytes
from ocr.text_reconstruction import reconstruct_text

PRODUCTION_DETECTOR_NAME = "Production Regex + spaCy NER + Context Guard"


def _detect_with_ocr_context(
    text: str,
    segment_mappings: list[dict[str, Any]] | None,
    detect_fn: Callable[[str], list[dict[str, Any]]],
    check_missing_fields: bool,
) -> dict[str, Any]:
    """Run OCR numeric normalization + live production detector + OCR label refinement."""
    if not text:
        return {
            "detections": [],
            "original_text": "",
            "normalized_text": "",
            "normalization_audit": [],
            "field_issues": [],
        }

    norm_bundle = normalize_numeric_ocr_fields(
        text,
        segment_mappings=segment_mappings,
        check_missing_fields=check_missing_fields,
    )
    normalized_text = norm_bundle["normalized_text"]
    raw_detections = detect_fn(normalized_text)
    refined = refine_ocr_detections(
        reconstructed_text=text,
        normalized_text=normalized_text,
        raw_detections=raw_detections,
        segment_mappings=segment_mappings,
        numeric_candidates=norm_bundle["numeric_candidates"],
    )

    for item in refined:
        start = int(item["start"])
        end = int(item["end"])
        if start < 0 or end <= start or end > len(text):
            raise ValueError(f"Invalid PII detection span [{start}:{end}] for text len {len(text)}")
        item["type"] = str(item["type"]).strip().lower()
        item["action"] = get_pii_action(item["type"])

    return {
        "detections": refined,
        "original_text": text,
        "normalized_text": normalized_text,
        "normalization_audit": norm_bundle["normalization_audit"],
        "field_issues": norm_bundle["field_issues"],
    }


def _build_safe_detection_metadata(
    mapped_detections: list[dict[str, Any]],
    context_detections: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return strictly non-PII detection metadata for API responses (no raw text)."""
    evidence_by_span = {
        (det["start"], det["end"]): det["context_evidence"]
        for det in context_detections
        if "context_evidence" in det
    }
    metadata: list[dict[str, Any]] = []
    for item in mapped_detections:
        entry = {
            "type": item["type"],
            "source": item["source"],
            "action": item["action"],
            "mapping_status": item["mapping_status"],
            "min_confidence": item["min_confidence"],
            "low_confidence": item["low_confidence"],
            "box_count": len(item["boxes"]),
        }
        ev = evidence_by_span.get((item["start"], item["end"]))
        if ev:
            entry["context_evidence"] = ev
        metadata.append(entry)
    return metadata


def _is_mask_edge_artifact(
    seg: dict[str, Any],
    masked_rects: list[list[int]],
    pixel_passed: bool,
    mode: str,
) -> bool:
    """Ignore pass-2 CRAFT noise touching verified black mask edges or spanning stacked masks."""
    if mode != "black" or not pixel_passed or not masked_rects:
        return False
    rect = seg.get("rect")
    if not rect or len(rect) != 4:
        return False
    sx1, sy1, sx2, sy2 = rect
    seg_area = max(1, (sx2 - sx1) * (sy2 - sy1))
    inter_area = 0
    overlapped_masks = 0
    for mx1, my1, mx2, my2 in masked_rects:
        ix1, iy1 = max(sx1, mx1), max(sy1, my1)
        ix2, iy2 = min(sx2, mx2), min(sy2, my2)
        if ix2 > ix1 and iy2 > iy1:
            overlapped_masks += 1
            inter_area += (ix2 - ix1) * (iy2 - iy1)
    if overlapped_masks == 0:
        return False
    compact = re.sub(r"\s+", "", str(seg.get("text", "")))
    overlap_ratio = inter_area / seg_area
    if overlapped_masks >= 2 and overlap_ratio >= 0.30 and len(compact) <= 2:
        return True
    if overlap_ratio >= 0.50:
        return not any(ch.isalnum() for ch in compact)
    return len(compact) <= 2 and not any(ch.isalnum() for ch in compact)


def verify_redacted_image(
    redacted_image_path: str | Path,
    first_pass_segments: list[dict[str, Any]],
    mapped_detections: list[dict[str, Any]],
    redaction_result: dict[str, Any],
    detect_fn: Callable[[str], list[dict[str, Any]]],
    redact_fn: Callable[[str, list[dict[str, Any]]], str],
    verify_fn: Callable[[str], tuple[bool, list[dict[str, Any]]]],
    first_pass_bundle: dict[str, Any],
    first_pass_detections: list[dict[str, Any]],
    min_confidence: float = MIN_CONFIDENCE,
) -> dict[str, Any]:
    """Run pixel checks, second-pass OCR, residual PII checks, and fail-closed outgoing text gate."""
    mode = redaction_result.get("mode", "black")
    masked_rects = redaction_result.get("masked_rects", [])

    if mode == "black":
        pixel_result = verify_pixel_masking(redacted_image_path, masked_rects)
    else:
        pixel_result = {
            "passed": False,
            "regions_checked": len(masked_rects),
            "region_checks": [],
            "note": "Non-black redaction is not irreversible.",
        }

    # Second-pass OCR on the redacted image.
    second_pass_segments = extract_text(redacted_image_path, enable_roi_recovery=False)
    second_pass_text, second_pass_mappings = reconstruct_text(second_pass_segments)

    second_pass_bundle = _detect_with_ocr_context(
        second_pass_text,
        segment_mappings=second_pass_mappings,
        detect_fn=detect_fn,
        check_missing_fields=False,
    )
    residual_pii = second_pass_bundle["detections"]
    residual_redact = [item for item in residual_pii if item["action"] == REDACT]
    residual_warn = [item for item in residual_pii if item["action"] == WARN]

    # Outgoing sanitized-text verification using first-pass detections + production verifier.
    field_issues = first_pass_bundle.get("field_issues", [])
    warn_items = [d for d in mapped_detections if d["action"] == WARN]
    redact_items = [d for d in mapped_detections if d["action"] == REDACT]

    sanitized_text: str | None = None
    text_verified = False
    text_remaining: list[dict[str, Any]] = []
    if not field_issues and first_pass_bundle.get("normalized_text"):
        candidate_text = redact_fn(
            first_pass_bundle["normalized_text"],
            first_pass_detections,
        )
        text_verified, text_remaining = verify_fn(candidate_text)
        if text_verified:
            sanitized_text = candidate_text
    elif not first_pass_bundle.get("normalized_text") and not field_issues:
        sanitized_text = ""
        text_verified = True

    uncertain_items = [
        d for d in mapped_detections
        if (
            d["action"] in {REDACT, WARN}
            and (d["mapping_status"] in {"uncertain", "partial_mapping"} or not d.get("boxes"))
        )
        or d["mapping_status"] in {"uncertain", "partial_mapping"}
    ]
    low_conf_pii = [
        d for d in mapped_detections
        if d["low_confidence"] and d["action"] in {REDACT, WARN}
    ]
    low_conf_segments = [
        seg["segment_index"]
        for seg in first_pass_segments
        if seg["confidence"] < min_confidence
    ]
    low_conf_second_pass_segments = [
        seg["segment_index"]
        for seg in second_pass_segments
        if seg["confidence"] < min_confidence
        and not _is_mask_edge_artifact(seg, masked_rects, bool(pixel_result["passed"]), mode)
    ]

    reasons: list[str] = []
    if not first_pass_segments:
        reasons.append("No readable text could be extracted from the image.")
    if uncertain_items:
        reasons.append(
            f"{len(uncertain_items)} PII detection(s) could not be reliably mapped to image coordinates."
        )
    if residual_redact:
        reasons.append(
            f"{len(residual_redact)} residual REDACT PII span(s) remained readable on second-pass OCR."
        )
    if residual_warn:
        reasons.append(
            f"{len(residual_warn)} residual WARN-category detection(s) remained readable after masking."
        )
    for issue in field_issues:
        reasons.append(issue["reason"])
    if low_conf_pii:
        reasons.append(
            f"{len(low_conf_pii)} PII detection(s) overlapped low-confidence (<{min_confidence}) OCR segments."
        )
    if mode == "black" and masked_rects and not pixel_result["passed"]:
        reasons.append("Pixel verification failed on one or more masked regions.")
    if mode != "black":
        reasons.append("Experimental blur mode is not irreversible black masking.")
    if low_conf_segments or low_conf_second_pass_segments:
        reasons.append("One or more OCR segments fell below the minimum confidence threshold.")
    if not text_verified and not field_issues:
        reasons.append("Sanitized OCR text failed outgoing verification.")

    has_pixel_failure = mode == "black" and bool(masked_rects) and not pixel_result["passed"]

    if not first_pass_segments:
        status = "Not Verified"
        verified = False
    elif uncertain_items:
        status = "Blocked"
        verified = False
    elif residual_redact or low_conf_pii or has_pixel_failure or (not text_verified and not field_issues):
        status = "Not Verified"
        verified = False
    elif residual_warn or field_issues:
        status = "Needs Review"
        verified = False
    elif mode != "black" or low_conf_segments or low_conf_second_pass_segments:
        status = "Partial"
        verified = False
    else:
        status = "Verified"
        verified = True

    llm_allowed = bool(verified and text_verified and sanitized_text is not None)

    return {
        "status": status,
        "verified": verified,
        "llm_allowed": llm_allowed,
        "reasons": reasons,
        "detector_name": PRODUCTION_DETECTOR_NAME,
        "warning_categories": sorted({d["type"] for d in (warn_items + residual_warn)}),
        "redacted_categories": sorted({d["type"] for d in redact_items}),
        "residual_redact_categories": sorted({item["type"] for item in residual_redact}),
        "residual_warn_categories": sorted({item["type"] for item in residual_warn}),
        "remaining_text_categories": sorted({f"{item['type']} ({item['source']})" for item in text_remaining}),
        "masked_box_count": len(masked_rects),
        "pixel_verification_passed": bool(pixel_result["passed"]),
        "sanitized_text": sanitized_text if llm_allowed else None,
        "normalization_audit": first_pass_bundle.get("normalization_audit", []),
        "field_issues": field_issues,
        "first_pass_segment_count": len(first_pass_segments),
        "second_pass_segment_count": len(second_pass_segments),
    }


def run_ocr_redaction_pipeline(
    image_bytes: bytes,
    filename: str | None,
    content_type: str | None,
    detect_fn: Callable[[str], list[dict[str, Any]]],
    redact_fn: Callable[[str, list[dict[str, Any]]], str],
    verify_fn: Callable[[str], tuple[bool, list[dict[str, Any]]]],
    padding: int = DEFAULT_PADDING_PX,
    min_confidence: float = MIN_CONFIDENCE,
) -> dict[str, Any]:
    """Execute full validate -> OCR -> detect -> mask -> 2nd-pass verify in temporary storage."""
    suffix = validate_image_bytes(image_bytes, filename=filename, content_type=content_type)

    with tempfile.TemporaryDirectory(prefix="privacy_ocr_") as tmpdir:
        tmp_root = Path(tmpdir)
        input_path = tmp_root / f"input{suffix}"
        output_path = tmp_root / "redacted.png"
        input_path.write_bytes(image_bytes)

        first_pass_segments = extract_text(input_path)
        reconstructed_text, mappings = reconstruct_text(first_pass_segments)

        first_pass_bundle = _detect_with_ocr_context(
            reconstructed_text,
            segment_mappings=mappings,
            detect_fn=detect_fn,
            check_missing_fields=True,
        )
        detections = first_pass_bundle["detections"]
        mapped = map_detections_to_bboxes(
            reconstructed_text,
            detections,
            mappings,
            min_confidence=min_confidence,
        )
        masked_seg_indices = {
            idx
            for det in mapped
            if det["action"] in {REDACT, WARN}
            for idx in det.get("segment_indices", [])
        }
        safe_neighbor_rects = [
            list(seg["rect"])
            for seg in first_pass_segments
            if seg["segment_index"] not in masked_seg_indices and seg.get("rect")
        ]
        red_res = redact_image(
            input_path,
            mapped,
            output_path=output_path,
            padding=padding,
            mode="black",
            safe_neighbor_rects=safe_neighbor_rects,
        )
        verification = verify_redacted_image(
            redacted_image_path=output_path,
            first_pass_segments=first_pass_segments,
            mapped_detections=mapped,
            redaction_result=red_res,
            detect_fn=detect_fn,
            redact_fn=redact_fn,
            verify_fn=verify_fn,
            first_pass_bundle=first_pass_bundle,
            first_pass_detections=detections,
            min_confidence=min_confidence,
        )

        safe_detections = _build_safe_detection_metadata(mapped, detections)
        redacted_image_b64: str | None = None
        if verification["verified"] and verification["llm_allowed"] and output_path.exists():
            redacted_image_b64 = base64.b64encode(output_path.read_bytes()).decode("ascii")

    return {
        "verification_status": verification["status"],
        "verified": verification["verified"],
        "llm_allowed": verification["llm_allowed"],
        "redacted_image_base64": redacted_image_b64,
        "redacted_image_mime": "image/png" if redacted_image_b64 is not None else None,
        "sanitized_text": verification["sanitized_text"],
        "detections": safe_detections,
        "warning_categories": verification["warning_categories"],
        "redacted_categories": verification["redacted_categories"],
        "residual_redact_categories": verification["residual_redact_categories"],
        "residual_warn_categories": verification["residual_warn_categories"],
        "masked_box_count": verification["masked_box_count"],
        "pixel_verification_passed": verification["pixel_verification_passed"],
        "reasons": verification["reasons"],
        "detector_name": verification["detector_name"],
        "first_pass_segment_count": verification["first_pass_segment_count"],
        "second_pass_segment_count": verification["second_pass_segment_count"],
    }
