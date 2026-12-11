
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Callable

import cv2

from .confidence_policy import (
    LOW_CONF_REASON,
    UNREADABLE_LABEL,
    ConfidencePolicy,
    placeholder_for,
    unreadable_mask_items,
)
from .easyocr_detector import EasyOCRDetector
from .pii_bridge import OCRPIIBridge
from .redactor import ImageRedactor, redact_image


class ReleaseBlocked(ValueError):
    """Intentional fail-closed block. Still a ValueError, so existing callers keep working.

    stage:           where the page was stopped
    masked_segments: what had been selected for masking at that point (labels and
                     reasons only, never text)"""

    def __init__(self, message, stage="unknown", masked_segments=()):
        super().__init__(message)
        self.stage = stage
        self.masked_segments = list(masked_segments)


class OCRPipeline:

    def __init__(self, gpu=False):
        self.detector = EasyOCRDetector(
            languages=["en"],
            gpu=gpu
        )

    # =====================================================
    # LEGACY METHODS
    # =====================================================

    def extract_text(self, image_path):
        return self.detector.detect(str(image_path))

    def save_ocr_results(self, detections, output_path):
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(
                detections,
                file,
                indent=4,
                ensure_ascii=False
            )

    def redact(self, image_path, detections, output_path, method="black"):
        redact_image(
            image_path=image_path,
            detections=detections,
            output_path=output_path,
            method=method
        )

    def process(
        self,
        image_path,
        ocr_output_path=None,
        redaction_detections=None,
        redacted_output_path=None,
        redaction_method="black"
    ):
        detections = self.extract_text(image_path)

        if ocr_output_path:
            self.save_ocr_results(detections, ocr_output_path)

        if redaction_detections and redacted_output_path:
            self.redact(
                image_path,
                redaction_detections,
                redacted_output_path,
                redaction_method
            )

        return detections

    # =====================================================
    # OCR RECONSTRUCTION
    # =====================================================

    @staticmethod
    def _box_metrics(bounding_box):
        points = [
            (float(point[0]), float(point[1]))
            for point in bounding_box
        ]

        xs = [point[0] for point in points]
        ys = [point[1] for point in points]

        return {
            "left": min(xs),
            "right": max(xs),
            "top": min(ys),
            "bottom": max(ys),
            "center_y": (min(ys) + max(ys)) / 2,
            "height": max(ys) - min(ys)
        }

    def reconstruct_text(self, detections):

        prepared = []

        for detection in detections:
            text = detection.get("text", "").strip()
            box = detection.get("bounding_box")
            confidence = detection.get("confidence")

            if not text or not box or confidence is None:
                continue

            if len(box) < 4:
                raise ValueError("Invalid OCR bounding polygon")

            confidence = float(confidence)

            if not 0 <= confidence <= 1:
                raise ValueError("Invalid OCR confidence")

            prepared.append({
                "text": text,
                "bounding_box": box,
                "confidence": confidence,
                **self._box_metrics(box)
            })

        if not prepared:
            raise ValueError("OCR detected no usable text")

        # Sort approximately from top to bottom.
        prepared.sort(
            key=lambda item: (
                item["center_y"],
                item["left"]
            )
        )

        # Group segments into approximate text lines.
        lines = []

        for segment in prepared:

            best_line = None
            best_distance = float("inf")

            for line in lines:

                center = sum(
                    item["center_y"] for item in line
                ) / len(line)

                average_height = max(
                    1.0,
                    sum(
                        item["height"] for item in line
                    ) / len(line)
                )

                distance = abs(
                    segment["center_y"] - center
                )

                if (
                    distance <= average_height * 0.5
                    and distance < best_distance
                ):
                    best_line = line
                    best_distance = distance

            if best_line is None:
                lines.append([segment])
            else:
                best_line.append(segment)

        lines.sort(
            key=lambda line: min(
                item["top"] for item in line
            )
        )

        # Reconstruct text and offsets together.
        text_parts = []
        mapped_segments = []
        position = 0

        for line_index, line in enumerate(lines):

            line.sort(key=lambda item: item["left"])

            if line_index > 0:
                text_parts.append("\n")
                position += 1

            for segment_index, segment in enumerate(line):

                if segment_index > 0:

                    previous = line[
                        segment_index - 1
                    ]["text"]

                    current = segment["text"]

                    # Preserve common email-token boundaries. Only the
                    # boundary characters count: an '@' elsewhere inside a
                    # segment must not glue it to the neighbouring label
                    # ("Email" + "a@b" must not become "Emaila@b").
                    # A leading '+' is a phone prefix ("Phone" "+91-..."), not an
                    # address character, and a sentence-ending '.' before a
                    # capitalised word ("comments." "Share") is not a split token.
                    # '_', '-' and '.' only join when the segment they touch is a
                    # single token: prose ending in a stray '_' ("faster miornings_"
                    # + "Unsubscribe") must not become a username.
                    if (
                        previous.endswith(("@", "+"))
                        or current.startswith("@")
                        or (
                            previous.endswith(("_", "-"))
                            and " " not in previous
                        )
                        or (
                            previous.endswith(".")
                            and " " not in previous
                            and not current[:1].isupper()
                        )
                        or (
                            current.startswith((".", "_", "-"))
                            and " " not in current
                        )
                    ):
                        separator = ""
                    else:
                        separator = " "

                    text_parts.append(separator)
                    position += len(separator)

                segment_text = segment["text"]

                start = position
                end = start + len(segment_text)

                mapped_segments.append({
                    "index": len(mapped_segments),
                    "text": segment_text,
                    "start": start,
                    "end": end,
                    "bounding_box": segment["bounding_box"],
                    "confidence": segment["confidence"]
                })

                text_parts.append(segment_text)
                position = end

        reconstructed_text = "".join(text_parts)

        mean_confidence = sum(
            item["confidence"]
            for item in mapped_segments
        ) / len(mapped_segments)

        return (
            reconstructed_text,
            mapped_segments,
            mean_confidence
        )

    # =====================================================
    # INITIAL OCR CONFIDENCE VALIDATION
    # =====================================================

    @staticmethod
    def _validate_ocr_confidence(
        segments,
        mean_confidence,
        minimum_mean=0.50,
        minimum_segment=0.60
    ):

        if mean_confidence < minimum_mean:
            raise ValueError(
                "Initial OCR confidence too low"
            )

        low_confidence_segments = [
            segment
            for segment in segments
            if segment["confidence"] < minimum_segment
        ]

        if low_confidence_segments:
            raise ValueError(
                f"{len(low_confidence_segments)} OCR segment(s) "
                "have low confidence. Release blocked."
            )

        return True

    # =====================================================
    # VERIFICATION OCR CONFIDENCE VALIDATION
    # =====================================================

    @staticmethod
    def _validate_verification_ocr_confidence(
        segments,
        mapped,
        minimum_mean=0.50,
        minimum_segment=0.60,
        policy=None,
        trusted_boxes=None
    ):
        """
        Check OCR confidence only in regions not substantially
        overlapping intentionally redacted image regions.

        trusted_boxes: regions the first pass read confidently and did not
        mask. Their pixels are unchanged, so the text there was already
        scanned; a second-pass segment sitting on one (and touching no mask)
        is OCR jitter, not new content, and is not judged again. Everything
        else is still held to the confidence policy, and the second-pass
        detector still scans all of the text.

        Redacted regions are checked separately through pixel
        verification.
        """

        masked_boxes = [
            OCRPipeline._box_metrics(
                item["bounding_box"]
            )
            for item in mapped
        ]

        unmasked_segments = []

        for segment in segments:

            metrics = OCRPipeline._box_metrics(
                segment["bounding_box"]
            )

            overlaps_redaction = (
                OCRPipeline._covered_fraction(metrics, masked_boxes) >= 0.50
            )

            if not overlaps_redaction:
                unmasked_segments.append(segment)

        if not unmasked_segments:
            raise ValueError(
                "No unmasked OCR regions available for verification"
            )

        population = list(unmasked_segments)
        overall_mean = (
            sum(item["confidence"] for item in unmasked_segments)
            / len(unmasked_segments)
        )

        if trusted_boxes:
            unmasked_segments = [
                segment for segment in unmasked_segments
                if not OCRPipeline._explained_by_first_pass(
                    segment, trusted_boxes, masked_boxes
                )
            ]
            if not unmasked_segments:
                return True

        if policy is not None:
            # Same limits as the initial pass. Regions cannot be masked at this
            # point, so any violation blocks release (fail closed).
            try:
                policy.evaluate(
                    unmasked_segments,
                    overall_mean,
                    population=population
                )
            except ValueError as error:
                raise ValueError(
                    f"Verification pass: {error}"
                ) from error

            return True

        mean_confidence = sum(
            item["confidence"]
            for item in unmasked_segments
        ) / len(unmasked_segments)

        if mean_confidence < minimum_mean:
            raise ValueError(
                "Unmasked verification OCR confidence too low"
            )

        low_confidence_segments = [
            item
            for item in unmasked_segments
            if item["confidence"] < minimum_segment
        ]

        if low_confidence_segments:
            raise ValueError(
                f"{len(low_confidence_segments)} unmasked "
                "verification OCR segment(s) have low confidence. "
                "Release blocked."
            )

        return True

    # =====================================================
    # PII SPAN VALIDATION
    # =====================================================

    _FIELD_LABELS = frozenset({
        "name", "full name", "first name", "last name", "address",
        "shipping address", "billing address", "delivery address",
        "phone", "phone number", "mobile", "mobile number", "contact",
        "contact number", "email", "e-mail", "email address", "card",
        "card number", "dob", "date of birth", "account", "account number",
    })

    # A 6-digit postal code that is not part of a longer number, price or '#id'.
    _POSTCODE = re.compile(r"(?<![\d#$.,])[1-9]\d{5}(?![\d.])")

    # One number: digits joined by single spaces, hyphens or dots (not by words).
    _NUMBER_RUN = re.compile(r"\d(?:[\s.\-]?\d)+")

    _FIELD_PREFIXES = (
        "billed to", "bill to", "ship to", "shipped to", "signed in as",
    )

    @staticmethod
    def _field_label(text):
        return text.strip().rstrip(":").strip().lower()

    @staticmethod
    def _same_row(a, b):
        ma, mb = OCRPipeline._box_metrics(a["bounding_box"]), OCRPipeline._box_metrics(b["bounding_box"])
        centre = (mb["top"] + mb["bottom"]) / 2
        return ma["top"] <= centre <= ma["bottom"] and mb["left"] >= ma["right"] - 2

    @staticmethod
    def _enhanced_copy(image_path, directory, factor=2.0):
        """Contrast-limited equalisation plus upscaling, for hard (low-contrast / small) pages."""
        image = cv2.imread(str(image_path))
        if image is None:
            return None
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        lightness, a, b = cv2.split(lab)
        lightness = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lightness)
        image = cv2.cvtColor(cv2.merge((lightness, a, b)), cv2.COLOR_LAB2BGR)
        image = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
        path = Path(directory) / "enhanced.png"
        return path if cv2.imwrite(str(path), image) else None

    def _extract_best(self, image_path, minimum_segment=0.60, enhance=True, factor=2.0):
        """OCR the page; if some segment is uncertain, retry on an enhanced copy and keep the
        retry only when it is strictly better (fewer uncertain segments, then higher mean).
        Boxes are scaled back, so masking and verification still use original coordinates."""
        detections = self.extract_text(image_path)
        if not enhance or not any(
                float(d.get("confidence", 1.0)) < minimum_segment for d in detections):
            return detections

        def score(items):
            confidences = [float(d.get("confidence", 0.0)) for d in items] or [0.0]
            return (sum(c < minimum_segment for c in confidences),
                    -sum(confidences) / len(confidences))

        with tempfile.TemporaryDirectory() as directory:
            enhanced = self._enhanced_copy(image_path, directory, factor)
            if enhanced is None:
                return detections
            try:
                retry = self.extract_text(enhanced)
            except Exception:
                return detections                      # the original read stays authoritative
        if not retry:
            return detections
        retry = [
            {**d, "bounding_box": [[float(x) / factor, float(y) / factor]
                                   for x, y in d["bounding_box"]]}
            for d in retry
        ]
        return retry if score(retry) < score(detections) else detections

    @staticmethod
    def _covered_fraction(metrics, boxes):
        """Fraction of a segment's box covered by the UNION of the mask boxes.

        Several masks can each cover under half of one wide segment yet hide most of it
        together; summing or testing them one by one gets that wrong."""
        left, right = metrics["left"], metrics["right"]
        top, bottom = metrics["top"], metrics["bottom"]
        area = max(1.0, (right - left) * (bottom - top))
        clipped = [
            (max(left, b["left"]), min(right, b["right"]),
             max(top, b["top"]), min(bottom, b["bottom"]))
            for b in boxes
        ]
        clipped = [c for c in clipped if c[1] > c[0] and c[3] > c[2]]
        if not clipped:
            return 0.0
        xs = sorted({c[0] for c in clipped} | {c[1] for c in clipped})
        covered = 0.0
        for x0, x1 in zip(xs, xs[1:]):
            spans = sorted((c[2], c[3]) for c in clipped if c[0] <= x0 and c[1] >= x1)
            reach, height = None, 0.0
            for y0, y1 in spans:
                if reach is None or y0 > reach:
                    height += y1 - y0
                    reach = y1
                elif y1 > reach:
                    height += y1 - reach
                    reach = y1
            covered += (x1 - x0) * height
        return covered / area

    @staticmethod
    def _drop_reading_noise(spans, segments, trusted_boxes, masked_boxes, minimum_segment):
        """Second-pass detections that sit only on garbled re-reads of untouched text.

        If every second-pass segment under a span is below the confidence floor AND sits on
        text the first pass read confidently and scanned (pixels unchanged, no mask touched),
        the span is the detector reacting to OCR noise ("Shop Support" -> "Shon_Sunpo"), not to
        something the redaction left behind. Any span on a confidently read segment, on a
        segment touching a mask, or on new content still blocks."""
        kept = []
        for span in spans:
            under = [s for s in segments if s["start"] < span["end"] and s["end"] > span["start"]]
            noise = bool(under) and all(
                s["confidence"] < minimum_segment
                and OCRPipeline._explained_by_first_pass(s, trusted_boxes, masked_boxes)
                for s in under
            )
            if not noise:
                kept.append(span)
        return kept

    @staticmethod
    def _mask_artifacts(image_path, segments, mapped, minimum_confidence=0.60, margin=2, tolerance=25):
        """Second-pass segments that are only the OCR engine reading redaction bars.

        A segment touching a mask whose box holds NO glyph-like ink once the masks (plus a small
        margin) are removed cannot contain unmasked text: it is an artefact of the black bars
        ("F" read across a column of masks). Only LOW-confidence segments qualify: text the OCR
        reads confidently from a masked box is a failed redaction, never an artefact. Thin long rules and empty frames (form-field
        borders) are not text and do not count as ink; anything else left over does."""
        import numpy as np

        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            return []
        height, width = image.shape
        boxes = [OCRPipeline._box_metrics(item["bounding_box"]) for item in mapped]
        artifacts = []
        for segment in segments:
            if segment["confidence"] >= minimum_confidence:
                continue
            m = OCRPipeline._box_metrics(segment["bounding_box"])
            if OCRPipeline._covered_fraction(m, boxes) <= 0:
                continue
            x0, x1 = max(0, int(m["left"])), min(width, int(m["right"]) + 1)
            y0, y1 = max(0, int(m["top"])), min(height, int(m["bottom"]) + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            region = image[y0:y1, x0:x1].astype(int)
            keep = np.ones(region.shape, dtype=bool)
            for b in boxes:
                bx0, bx1 = int(b["left"]) - margin - x0, int(b["right"]) + margin + 1 - x0
                by0, by1 = int(b["top"]) - margin - y0, int(b["bottom"]) + margin + 1 - y0
                keep[max(0, by0):max(0, by1), max(0, bx0):max(0, bx1)] = False
            rest = region[keep]
            if rest.size == 0:
                artifacts.append(segment)
                continue
            ink = ((np.abs(region - np.median(rest)) > tolerance) & keep).astype(np.uint8)
            count, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
            glyph_like = False
            for k in range(1, count):
                w, h, area = (int(stats[k, cv2.CC_STAT_WIDTH]), int(stats[k, cv2.CC_STAT_HEIGHT]),
                              int(stats[k, cv2.CC_STAT_AREA]))
                long_side, short_side = max(w, h), min(w, h)
                thin_rule = long_side >= 40 and short_side <= 4
                empty_frame = long_side >= 40 and area / float(w * h) < 0.20
                if not (thin_rule or empty_frame):
                    glyph_like = True
                    break
            if not glyph_like:
                artifacts.append(segment)
        return artifacts

    @staticmethod
    def _explained_by_first_pass(segment, trusted_boxes, masked_boxes):
        def intersection(a, b):
            return (max(0, min(a["right"], b["right"]) - max(a["left"], b["left"]))
                    * max(0, min(a["bottom"], b["bottom"]) - max(a["top"], b["top"])))

        m = OCRPipeline._box_metrics(segment["bounding_box"])
        area = max(1.0, (m["right"] - m["left"]) * (m["bottom"] - m["top"]))
        if any(intersection(m, b) > 0 for b in masked_boxes):
            return False                               # touches a mask: judge it
        return any(
            intersection(m, OCRPipeline._box_metrics(box)) / area >= 0.50
            for box in trusted_boxes
        )

    @staticmethod
    def _address_neighbour(previous, current):
        """previous sits left of current on the same row, or directly above it, left-aligned."""
        if OCRPipeline._same_row(previous, current):
            return True
        a = OCRPipeline._box_metrics(previous["bounding_box"])
        b = OCRPipeline._box_metrics(current["bounding_box"])
        height = max(1.0, b["bottom"] - b["top"])
        return (
            0 <= b["top"] - a["bottom"] <= 1.5 * height
            and abs(a["left"] - b["left"]) <= 30
        )

    @staticmethod
    def _structural_mask_items(segments, already_masked_indices):
        """Layout-aware catch for PII the text detector cannot see.

        The detector only sees a flat string; the OCR layer also knows the layout. Masks are
        only ever ADDED here (the detector's own spans are untouched), so this can only make a
        page safer:
          - any segment containing '@' is an address (OCR loses dots: "name@mailtest org"),
            plus the neighbouring fragment when it is split at the '@';
          - a segment with 9+ digits is a phone/card/ID-like number;
          - the values to the right of a field label on the same row ("Name", "Address",
            "Mobile", ...), and values after prefixes such as "Billed to:".
        Over-masking a few words is the safe direction."""
        masked = set(already_masked_indices)
        items = []

        def add(index, label):
            if index in masked:
                return
            masked.add(index)
            items.append({
                "segment_index": index,
                "label": label,
                "bounding_box": segments[index]["bounding_box"]
            })

        for index, segment in enumerate(segments):
            text = segment["text"]
            lowered = text.strip().lower()

            if "@" in text:
                add(index, "email")
                if text.startswith("@") and index > 0:
                    add(index - 1, "email")
                if text.endswith("@") and index + 1 < len(segments):
                    add(index + 1, "email")

            if OCRPipeline._POSTCODE.search(text) and "@" not in text:
                add(index, "postcode")
                # The street part of the address is often its own segment, directly
                # before the postcode line or on the row above it.
                if index > 0:
                    previous = segments[index - 1]
                    if (
                        OCRPipeline._field_label(previous["text"]) not in OCRPipeline._FIELD_LABELS
                        and OCRPipeline._address_neighbour(previous, segment)
                    ):
                        add(index - 1, "address_line")

            if any(
                sum(ch.isdigit() for ch in run.group()) >= 9
                for run in OCRPipeline._NUMBER_RUN.finditer(text)
            ):
                add(index, "number")

            if OCRPipeline._field_label(text) in OCRPipeline._FIELD_LABELS:
                for other_index, other in enumerate(segments):
                    if other_index != index and OCRPipeline._same_row(segment, other):
                        add(other_index, "field_value")

            elif lowered.startswith(OCRPipeline._FIELD_PREFIXES):
                add(index, "field_value")

        return items

    @staticmethod
    def _unmasked_at_segments(segments, mapped):
        """Verification-pass segments containing '@' that do not sit on a masked region."""
        masked_boxes = [OCRPipeline._box_metrics(item["bounding_box"]) for item in mapped]
        survivors = []
        for segment in segments:
            if "@" not in segment["text"]:
                continue
            m = OCRPipeline._box_metrics(segment["bounding_box"])
            if OCRPipeline._covered_fraction(m, masked_boxes) < 0.50:
                survivors.append(segment)
        return survivors

    @staticmethod
    def _validate_spans(spans, text_length):

        if spans is None:
            raise ValueError(
                "PII detector returned no response"
            )

        validated = []

        for span in spans:

            start = span.get("start")
            end = span.get("end")
            label = span.get("label")

            confidence = float(
                span.get("confidence", 1.0)
            )

            if (
                isinstance(start, bool)
                or isinstance(end, bool)
                or not isinstance(start, int)
                or not isinstance(end, int)
            ):
                raise ValueError(
                    "PII offsets must be integers"
                )

            if (
                not isinstance(label, str)
                or not label.strip()
            ):
                raise ValueError("Invalid PII label")

            if not 0 <= start < end <= text_length:
                raise ValueError(
                    "PII span outside reconstructed text"
                )

            if not 0 <= confidence <= 1:
                raise ValueError(
                    "Invalid PII confidence"
                )

            validated.append({
                "start": start,
                "end": end,
                "label": label.strip(),
                "confidence": confidence
            })

        return sorted(
            validated,
            key=lambda item: (
                item["start"],
                item["end"]
            )
        )

    # =====================================================
    # SEGMENT-LEVEL TEXT SANITIZATION
    # =====================================================

    @staticmethod
    def _sanitize_text(text, mapped, segments):

        replacements = {}

        for item in mapped:

            index = item["segment_index"]

            replacements.setdefault(
                index,
                set()
            ).add(item["label"])

        if not replacements:
            return text

        ranges = []

        for index, labels in replacements.items():

            segment = segments[index]

            ranges.append({
                "start": segment["start"],
                "end": segment["end"],
                "label": "+".join(sorted(labels))
            })

        ranges.sort(
            key=lambda item: item["start"]
        )

        merged = []

        for item in ranges:

            if (
                merged
                and item["start"] < merged[-1]["end"]
            ):

                merged[-1]["end"] = max(
                    merged[-1]["end"],
                    item["end"]
                )

                labels = set(
                    merged[-1]["label"].split("+")
                )

                labels.update(
                    item["label"].split("+")
                )

                merged[-1]["label"] = "+".join(
                    sorted(labels)
                )

            else:
                merged.append(item.copy())

        parts = []
        position = 0

        for item in merged:

            parts.append(
                text[position:item["start"]]
            )

            parts.append(
                placeholder_for(item["label"])
            )

            position = item["end"]

        parts.append(text[position:])

        return "".join(parts)

    # =====================================================
    # MASK REPORTING
    # =====================================================

    @staticmethod
    def _describe_masked(mapped, low_indices):
        """One entry per masked segment with its reasons, for logs and evaluation."""

        reasons = {}
        boxes = {}

        for item in mapped:
            index = item["segment_index"]
            boxes[index] = item["bounding_box"]

            if item["label"] != UNREADABLE_LABEL:
                reasons.setdefault(index, set()).add(
                    f"PII_{item['label']}"
                )

        for index in low_indices:
            reasons.setdefault(index, set()).add(LOW_CONF_REASON)

        return [
            {
                "segment_index": index,
                "bounding_box": [
                    [float(point[0]), float(point[1])]
                    for point in boxes[index]
                ],
                "reasons": sorted(reasons[index])
            }
            for index in sorted(boxes)
        ]

    # =====================================================
    # PIXEL VERIFICATION
    # =====================================================

    @staticmethod
    def _verify_black_regions(image_path, mapped):

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(
                "Could not reload redacted image"
            )

        redactor = ImageRedactor(
            method="black",
            padding=3
        )

        for item in mapped:

            x1, y1, x2, y2 = redactor._get_coordinates(
                item["bounding_box"],
                image.shape
            )

            region = image[
                y1:y2 + 1,
                x1:x2 + 1
            ]

            if (
                region.size == 0
                or not (region == 0).all()
            ):
                raise ValueError(
                    "Redaction pixel verification failed"
                )

        return True

    # =====================================================
    # VERIFIED PRIVACY PIPELINE
    # =====================================================

    def process_verified(
        self,
        image_path,
        output_path,
        pii_detector: Callable[
            [str],
            list[dict[str, Any]]
        ],
        method="black",
        minimum_mean_ocr_confidence=0.50,
        minimum_segment_ocr_confidence=0.60,
        max_low_conf_count_fraction=0.30,
        max_low_conf_area_fraction=0.30,
        block_on_risky_low_conf=True,
        low_conf_mode="mask",
        enhance_retry=True
    ):
        """
        low_conf_mode="mask"  : mask uncertain segments, block only past the limits
        low_conf_mode="block" : legacy behaviour, any uncertain segment blocks the page
        """

        image_path = Path(image_path)
        output_path = Path(output_path)

        if method != "black":
            raise ValueError(
                "Verified processing requires black masking"
            )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        temporary_path = None
        stage = "initial_ocr"
        mapped = []

        try:

            # 1. Initial OCR.
            initial_detections = self._extract_best(
                image_path,
                minimum_segment_ocr_confidence,
                enhance_retry
            )

            (
                text,
                segments,
                mean_confidence
            ) = self.reconstruct_text(
                initial_detections
            )

            # 2. Apply the confidence policy: mask uncertain segments,
            #    block only when the limits are exceeded.
            policy = ConfidencePolicy(
                minimum_mean=minimum_mean_ocr_confidence,
                minimum_segment=minimum_segment_ocr_confidence,
                max_low_count_fraction=max_low_conf_count_fraction,
                max_low_area_fraction=max_low_conf_area_fraction,
                block_on_risky_low_conf=block_on_risky_low_conf,
                mode=low_conf_mode
            )

            # The mean gate runs now; the per-segment limits run after PII
            # mapping (4b), because a segment that is blacked out for PII
            # cannot leak whatever it says, however poorly it was read.
            if mean_confidence < minimum_mean_ocr_confidence:
                raise ValueError("Initial OCR confidence too low")

            # 3. Detect and validate PII.
            stage = "detection"
            spans = self._validate_spans(
                pii_detector(text),
                len(text)
            )

            # 4. Map PII spans to OCR segments.
            mapped = OCRPIIBridge.map_spans_to_segments(
                segments,
                spans
            )

            if spans and not mapped:
                raise ValueError(
                    "PII spans could not be mapped"
                )

            # 4a. Layout-aware structural catch (see _structural_mask_items).
            mapped = mapped + self._structural_mask_items(
                segments,
                {item["segment_index"] for item in mapped}
            )

            stage = "initial_policy"

            # 4b. Apply the confidence policy to the segments that are NOT
            #     already masked for PII, then add those uncertain segments
            #     to the mask list (once per segment).
            #     From here on, `mapped` holds every region that is masked.
            decision = policy.evaluate(
                segments,
                mean_confidence,
                covered_indices={item["segment_index"] for item in mapped}
            )

            mapped = mapped + unreadable_mask_items(
                decision.low_indices,
                segments,
                {item["segment_index"] for item in mapped}
            )

            # 5. Sanitize affected OCR segments.
            sanitized_text = self._sanitize_text(
                text,
                mapped,
                segments
            )

            # 6. Create temporary image.
            with tempfile.NamedTemporaryFile(
                suffix=".png",
                dir=output_path.parent,
                delete=False
            ) as temp_file:

                temporary_path = Path(
                    temp_file.name
                )

            redactor_detections = [
                {
                    "bounding_box": item["bounding_box"]
                }
                for item in mapped
            ]

            if redactor_detections:

                self.redact(
                    image_path,
                    redactor_detections,
                    temporary_path,
                    "black"
                )

            else:

                image = cv2.imread(
                    str(image_path)
                )

                if (
                    image is None
                    or not cv2.imwrite(
                        str(temporary_path),
                        image
                    )
                ):
                    raise ValueError(
                        "Could not create temporary image"
                    )

            # 7. Verify actual saved redaction pixels.
            stage = "verification"
            if mapped:
                self._verify_black_regions(
                    temporary_path,
                    mapped
                )

            # 8. Re-run OCR on the redacted image.
            verification_detections = self._extract_best(
                temporary_path,
                minimum_segment_ocr_confidence,
                enhance_retry
            )

            if not verification_detections:
                raise ValueError(
                    "Verification OCR returned no text"
                )

            (
                verification_text,
                verification_segments,
                verification_confidence
            ) = self.reconstruct_text(
                verification_detections
            )

            artifacts = self._mask_artifacts(
                temporary_path, verification_segments, mapped,
                minimum_segment_ocr_confidence
            )
            artifact_ids = {id(segment) for segment in artifacts}
            checked_segments = [
                segment for segment in verification_segments
                if id(segment) not in artifact_ids
            ]

            masked_positions = {item["segment_index"] for item in mapped}
            trusted_boxes = [
                segment["bounding_box"]
                for position, segment in enumerate(segments)
                if segment["confidence"] >= minimum_segment_ocr_confidence
                and position not in masked_positions
            ]

            # 9. Validate only unmasked verification regions.
            self._validate_verification_ocr_confidence(
                checked_segments,
                mapped,
                minimum_mean=minimum_mean_ocr_confidence,
                minimum_segment=minimum_segment_ocr_confidence,
                policy=policy,
                trusted_boxes=trusted_boxes
            )

            # 10. Detect remaining PII.
            remaining_spans = self._validate_spans(
                pii_detector(verification_text),
                len(verification_text)
            )

            remaining_spans = [
                span for span in remaining_spans
                if not (
                    artifacts
                    and all(
                        id(segment) in artifact_ids
                        for segment in verification_segments
                        if segment["start"] < span["end"]
                        and segment["end"] > span["start"]
                    )
                    and any(
                        segment["start"] < span["end"]
                        and segment["end"] > span["start"]
                        for segment in verification_segments
                    )
                )
            ]

            remaining_spans = self._drop_reading_noise(
                remaining_spans,
                verification_segments,
                trusted_boxes,
                [self._box_metrics(item["bounding_box"]) for item in mapped],
                minimum_segment_ocr_confidence
            )

            surviving_at = self._unmasked_at_segments(
                checked_segments,
                mapped
            )

            if remaining_spans or surviving_at:
                labels = sorted({
                    str(span.get("label", "unknown"))
                    for span in remaining_spans
                } | ({"email"} if surviving_at else set()))
                raise ValueError(
                    "PII detected after redaction "
                    f"(categories: {', '.join(labels)}). Release blocked."
                )

            # 11. Release image only after all checks pass.
            os.replace(
                temporary_path,
                output_path
            )

            temporary_path = None

            return {
                "verified": True,
                "sanitized_text": sanitized_text,
                "redacted_image_path": str(output_path),
                "pii_count": len(spans),
                "redacted_segment_count": len(mapped),
                "low_confidence_segment_count": len(decision.low_indices),
                "masked_segments": self._describe_masked(
                    mapped,
                    decision.low_indices
                ),
                "initial_ocr_confidence": mean_confidence,
                "verification_ocr_confidence": verification_confidence
            }

        except ReleaseBlocked:
            raise

        except ValueError as error:
            if type(error) is not ValueError:
                raise  # a more specific block (e.g. the adapter's PolicyBlocked)
            raise ReleaseBlocked(
                str(error),
                stage=stage,
                masked_segments=self._describe_masked(
                    mapped,
                    [
                        item["segment_index"]
                        for item in mapped
                        if item["label"] == UNREADABLE_LABEL
                    ]
                )
            ) from error

        finally:

            if (
                temporary_path is not None
                and temporary_path.exists()
            ):
                temporary_path.unlink()
