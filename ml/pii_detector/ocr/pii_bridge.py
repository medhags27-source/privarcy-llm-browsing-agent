"""Maps character-level PII spans to EasyOCR segments (and therefore to bounding boxes).

Segment : {"index": i, "text", "start", "end", "bounding_box", "confidence"}
Span    : {"label", "start", "end", optional "confidence"}
Result  : [{"label", "bounding_box", "ocr_confidence", "pii_confidence", "segment_index"}, ...]

Rules
  * `start`/`end` are the exact offsets of the reconstructed text; they are never adjusted.
  * A span that touches any part of a segment masks that WHOLE segment, because an OCR box
    cannot be masked reliably in part. Spans are half-open: [start, end).
  * A span that touches no segment, a malformed span, or a malformed segment raises ValueError
    so the pipeline blocks the page. Nothing is dropped silently.
  * Error messages contain offsets only, never the PII text.
"""

from typing import Any


class OCRPIIBridge:

    @staticmethod
    def map_spans_to_segments(
        ocr_segments: list[dict[str, Any]],
        pii_spans: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:

        if ocr_segments is None or pii_spans is None:
            raise ValueError("OCR segments and PII spans are required")

        def is_int(value):
            return isinstance(value, int) and not isinstance(value, bool)

        for position, segment in enumerate(ocr_segments):
            if (
                not isinstance(segment, dict)
                or not is_int(segment.get("start"))
                or not is_int(segment.get("end"))
                or segment["start"] < 0
                or segment["end"] < segment["start"]
                or segment.get("bounding_box") is None
            ):
                raise ValueError(f"Invalid OCR segment at position {position}")

            # The pipeline looks segments up by list position.
            if segment.get("index", position) != position:
                raise ValueError(f"OCR segment index mismatch at position {position}")

        mapped = []
        seen = set()

        for span in pii_spans:
            if (
                not isinstance(span, dict)
                or not is_int(span.get("start"))
                or not is_int(span.get("end"))
                or span["start"] < 0
                or span["end"] <= span["start"]
                or not isinstance(span.get("label"), str)
                or not span["label"].strip()
            ):
                raise ValueError("Invalid PII span")

            label = span["label"].strip()

            touched = [
                position
                for position, segment in enumerate(ocr_segments)
                if segment["start"] < span["end"] and segment["end"] > span["start"]
            ]

            if not touched:
                raise ValueError(
                    f"PII span {span['start']}-{span['end']} overlaps no OCR segment"
                )

            for position in touched:
                key = (position, label)
                if key in seen:
                    continue
                seen.add(key)

                segment = ocr_segments[position]
                mapped.append({
                    "label": label,
                    "bounding_box": segment["bounding_box"],
                    "ocr_confidence": segment.get("confidence"),
                    "pii_confidence": span.get("confidence", 1.0),
                    "segment_index": position
                })

        return mapped
