"""Reconstruct readable text from OCR segments while preserving exact character offsets.

CRITICAL INVARIANT:
For every segment mapping returned by reconstruct_text():
    reconstructed_text[mapping["start"] : mapping["end"]] == mapping["text"]
"""

from typing import Any


def _same_visual_line(
    prev_rect: list[int],
    curr_rect: list[int],
    prev_text: str = "",
) -> bool:
    """Return True when two OCR boxes share the same logical line without crossing wide gutters."""
    if curr_rect[0] < prev_rect[0] - 20:
        return False
    x_gap = curr_rect[0] - prev_rect[2]
    if x_gap > 260 and not prev_text.rstrip().endswith((":", "=")):
        return False
    prev_mid_y = (prev_rect[1] + prev_rect[3]) / 2.0
    curr_mid_y = (curr_rect[1] + curr_rect[3]) / 2.0
    prev_height = max(12, prev_rect[3] - prev_rect[1])
    curr_height = max(12, curr_rect[3] - curr_rect[1])
    tolerance = max(prev_height, curr_height) * 0.55
    return abs(curr_mid_y - prev_mid_y) <= tolerance


def reconstruct_text(segments: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """Combine OCR segments into text plus validated character-offset mappings."""
    if not segments:
        return "", []

    parts: list[str] = []
    mappings: list[dict[str, Any]] = []
    cursor = 0
    prev_rect: list[int] | None = None
    prev_text = ""

    for seg in segments:
        seg_text = seg["text"]
        if not seg_text:
            continue

        if prev_rect is not None:
            separator = " " if _same_visual_line(prev_rect, seg["rect"], prev_text) else "\n"
            parts.append(separator)
            cursor += len(separator)

        start = cursor
        parts.append(seg_text)
        cursor += len(seg_text)
        end = cursor

        mappings.append(
            {
                "segment_index": seg["segment_index"],
                "text": seg_text,
                "start": start,
                "end": end,
                "bbox": seg["bbox"],
                "rect": seg["rect"],
                "confidence": seg["confidence"],
            }
        )
        prev_rect = seg["rect"]
        prev_text = seg_text

    reconstructed = "".join(parts)
    validate_offset_mappings(reconstructed, mappings)
    return reconstructed, mappings


def validate_offset_mappings(reconstructed_text: str, mappings: list[dict[str, Any]]) -> None:
    """Verify that every mapped [start:end] slice matches its original OCR text."""
    for item in mappings:
        start = item["start"]
        end = item["end"]
        expected = item["text"]
        actual = reconstructed_text[start:end]
        if actual != expected:
            raise ValueError(
                f"Character-offset mismatch for segment {item['segment_index']}: "
                f"expected {expected!r}, got {actual!r} at [{start}:{end}]"
            )
