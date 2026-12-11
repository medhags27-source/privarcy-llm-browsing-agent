"""Map character-level PII spans back to OCR segment bounding boxes."""

from typing import Any

from ocr.config import MIN_CONFIDENCE


def _overlap_chars(a_start: int, a_end: int, b_start: int, b_end: int, text: str) -> int:
    """Count overlapping non-whitespace characters between two character intervals."""
    s = max(a_start, b_start)
    e = min(a_end, b_end)
    if e <= s:
        return 0
    return sum(1 for ch in text[s:e] if not ch.isspace())


def _is_valid_rect(rect: Any) -> bool:
    """Return True when rect is [x1, y1, x2, y2] with positive area."""
    if not isinstance(rect, (list, tuple)) or len(rect) != 4:
        return False
    x1, y1, x2, y2 = rect
    return x2 > x1 and y2 > y1


def map_detections_to_bboxes(
    reconstructed_text: str,
    detections: list[dict[str, Any]],
    segment_mappings: list[dict[str, Any]],
    min_confidence: float = MIN_CONFIDENCE,
) -> list[dict[str, Any]]:
    """Map every PII detection to its overlapping OCR segment bounding boxes."""
    mapped_results: list[dict[str, Any]] = []

    for det in detections:
        d_start = det["start"]
        d_end = det["end"]
        if d_start < 0 or d_end <= d_start or d_end > len(reconstructed_text):
            raise ValueError(f"Invalid PII span offsets: [{d_start}:{d_end}]")

        matched_segments: list[dict[str, Any]] = []
        valid_box_segments: list[dict[str, Any]] = []
        covered_non_ws = 0

        for seg in segment_mappings:
            if seg["start"] < d_end and seg["end"] > d_start:
                matched_segments.append(seg)
                if _is_valid_rect(seg.get("rect")):
                    valid_box_segments.append(seg)
                    covered_non_ws += _overlap_chars(
                        d_start, d_end, seg["start"], seg["end"], reconstructed_text
                    )

        total_non_ws = sum(
            1 for ch in reconstructed_text[d_start:d_end] if not ch.isspace()
        )

        if not matched_segments or not valid_box_segments or (total_non_ws > 0 and covered_non_ws == 0):
            mapping_status = "uncertain"
        elif total_non_ws > 0 and covered_non_ws < total_non_ws:
            mapping_status = "partial_mapping"
        else:
            mapping_status = "mapped"

        low_conf_segments = [
            seg["segment_index"]
            for seg in matched_segments
            if seg["confidence"] < min_confidence
        ]

        if not matched_segments:
            min_seg_conf = 0.0
        else:
            min_seg_conf = min(seg["confidence"] for seg in matched_segments)

        mapped_results.append(
            {
                "type": det["type"],
                "start": d_start,
                "end": d_end,
                "source": det["source"],
                "action": det["action"],
                "segment_indices": [seg["segment_index"] for seg in matched_segments],
                "boxes": [list(seg["rect"]) for seg in valid_box_segments],
                "min_confidence": round(float(min_seg_conf), 4),
                "low_confidence": bool(low_conf_segments) or (not valid_box_segments),
                "mapping_status": mapping_status,
            }
        )

    return mapped_results
