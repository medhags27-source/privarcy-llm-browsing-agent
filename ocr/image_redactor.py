"""Visual image redaction using Pillow / OpenCV."""

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from ocr.config import (
    DEFAULT_BLUR_KERNEL,
    DEFAULT_PADDING_PX,
    MIN_MASK_DARK_RATIO,
    PIXEL_DARK_THRESHOLD,
    REDACT,
    WARN,
)
from ocr.ocr_engine import load_image_bgr


def _pad_and_clip_rect(
    rect: list[int],
    padding: int,
    img_width: int,
    img_height: int,
    safe_neighbor_rects: list[list[int]] | None = None,
) -> list[int]:
    """Expand [x1, y1, x2, y2] by `padding` pixels without clipping adjacent non-PII boxes."""
    x1, y1, x2, y2 = (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))
    px1 = max(0, x1 - padding)
    py1 = max(0, y1 - padding)
    px2 = min(img_width, x2 + padding)
    py2 = min(img_height, y2 + padding)

    for nrect in safe_neighbor_rects or ():
        nx1, ny1, nx2, ny2 = (int(nrect[0]), int(nrect[1]), int(nrect[2]), int(nrect[3]))
        if nx1 < px2 and nx2 > px1:
            if ny1 >= y2:
                py2 = min(py2, max(y2, ny1 - 1))
            elif ny2 <= y1:
                py1 = max(py1, min(y1, ny2 + 1))
        if ny1 < py2 and ny2 > py1:
            if nx1 >= x2:
                px2 = min(px2, max(x2, nx1 - 1))
            elif nx2 <= x1:
                px1 = max(px1, min(x1, nx2 + 1))

    return [px1, py1, px2, py2]


def _rects_overlap_or_close(a: list[int], b: list[int], gap: int = 4) -> bool:
    """Return True when two boxes overlap or sit on the same line within `gap` px."""
    same_band = not (a[3] < b[1] or b[3] < a[1])
    x_close = not (a[2] + gap < b[0] or b[2] + gap < a[0])
    return same_band and x_close


def merge_boxes(rects: list[list[int]]) -> list[list[int]]:
    """Merge overlapping or adjacent boxes so multi-segment entities mask cleanly."""
    if not rects:
        return []

    pending = [list(r) for r in rects]
    merged: list[list[int]] = []

    while pending:
        current = pending.pop(0)
        changed = True
        while changed:
            changed = False
            rest: list[list[int]] = []
            for other in pending:
                if _rects_overlap_or_close(current, other):
                    current = [
                        min(current[0], other[0]),
                        min(current[1], other[1]),
                        max(current[2], other[2]),
                        max(current[3], other[3]),
                    ]
                    changed = True
                else:
                    rest.append(other)
            pending = rest
        merged.append(current)

    return merged


def redact_image(
    image_source: str | Path,
    mapped_detections: list[dict[str, Any]],
    output_path: str | Path,
    padding: int = DEFAULT_PADDING_PX,
    mode: str = "black",
    safe_neighbor_rects: list[list[int]] | None = None,
) -> dict[str, Any]:
    """Apply visual masks for all REDACT detections and save to a distinct output file."""
    if mode not in {"black", "blur"}:
        raise ValueError(f"Unsupported redaction mode '{mode}'. Choose 'black' or 'blur'.")

    source_path = Path(image_source)
    dest_path = Path(output_path)

    if dest_path.resolve() == source_path.resolve():
        raise ValueError("Refusing to overwrite original input image; provide a separate output path.")

    image_bgr = load_image_bgr(source_path)
    img_h, img_w = image_bgr.shape[:2]
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    raw_rects: list[list[int]] = []
    skipped_uncertain = 0

    for item in mapped_detections:
        if item["action"] not in {REDACT, WARN}:
            continue
        if item["mapping_status"] == "uncertain" or not item["boxes"]:
            skipped_uncertain += 1
            continue
        for box in item["boxes"]:
            raw_rects.append(
                _pad_and_clip_rect(
                    box,
                    padding,
                    img_w,
                    img_h,
                    safe_neighbor_rects=safe_neighbor_rects,
                )
            )

    final_rects = merge_boxes(raw_rects)

    redacted_bgr = image_bgr.copy()
    for x1, y1, x2, y2 in final_rects:
        if x2 <= x1 or y2 <= y1:
            continue
        if mode == "black":
            cv2.rectangle(redacted_bgr, (x1, y1), (x2, y2), (0, 0, 0), thickness=-1)
        else:
            roi = redacted_bgr[y1:y2, x1:x2]
            k = DEFAULT_BLUR_KERNEL if DEFAULT_BLUR_KERNEL % 2 == 1 else DEFAULT_BLUR_KERNEL + 1
            redacted_bgr[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)

    redacted_rgb = cv2.cvtColor(redacted_bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(redacted_rgb).save(dest_path, format="PNG")

    return {
        "input_path": str(source_path),
        "output_path": str(dest_path),
        "mode": mode,
        "padding": padding,
        "masked_rects": final_rects,
        "skipped_uncertain": skipped_uncertain,
    }


def verify_pixel_masking(
    redacted_image_path: str | Path,
    masked_rects: list[list[int]],
    dark_threshold: int = PIXEL_DARK_THRESHOLD,
    min_dark_ratio: float = MIN_MASK_DARK_RATIO,
) -> dict[str, Any]:
    """Verify at the pixel level that every masked box is solidly black."""
    image_bgr = load_image_bgr(redacted_image_path)
    region_checks: list[dict[str, Any]] = []
    all_passed = True

    for rect in masked_rects:
        x1, y1, x2, y2 = rect
        roi = image_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            region_checks.append({"rect": rect, "dark_ratio": 0.0, "passed": False})
            all_passed = False
            continue

        dark_mask = np.all(roi <= dark_threshold, axis=2)
        dark_ratio = float(np.mean(dark_mask))
        passed = dark_ratio >= min_dark_ratio
        if not passed:
            all_passed = False

        region_checks.append(
            {
                "rect": rect,
                "dark_ratio": round(dark_ratio, 4),
                "passed": passed,
            }
        )

    return {
        "passed": all_passed,
        "regions_checked": len(region_checks),
        "region_checks": region_checks,
    }
