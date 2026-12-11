"""EasyOCR wrapper and upload validation for the integrated OCR pipeline.

`easyocr` is imported lazily inside `get_reader()` so importing `backend.main`
or running non-OCR endpoints/tests does not incur PyTorch startup overhead.
"""

import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, UnidentifiedImageError

from ocr.config import (
    MAX_IMAGE_BYTES,
    OCR_GPU,
    OCR_LANGUAGES,
    SUPPORTED_CONTENT_TYPES,
    SUPPORTED_EXTENSIONS,
)
from ocr.ocr_context import NUMERIC_LABEL_TO_CANONICAL, is_standalone_field_label

_READER: Any = None


class ImageValidationError(ValueError):
    """Raised when an uploaded or local image fails validation."""

    def __init__(self, message: str, status_code: int = 400):
        self.status_code = status_code
        super().__init__(message)


def validate_image_bytes(
    image_bytes: bytes,
    filename: str | None = None,
    content_type: str | None = None,
    max_bytes: int = MAX_IMAGE_BYTES,
) -> str:
    """Validate uploaded image size, MIME/extension, and actual Pillow image integrity.

    Returns the normalized file suffix (e.g. '.png').
    """
    if not image_bytes:
        raise ImageValidationError("Uploaded image is empty.", status_code=400)

    if len(image_bytes) > max_bytes:
        raise ImageValidationError(
            f"Uploaded image exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.",
            status_code=413,
        )

    suffix = Path(filename).suffix.lower() if filename else ""
    if suffix and suffix not in SUPPORTED_EXTENSIONS:
        raise ImageValidationError(
            f"Unsupported image extension '{suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
            status_code=415,
        )

    norm_ct = (content_type or "").split(";")[0].strip().lower()
    if norm_ct and norm_ct not in SUPPORTED_CONTENT_TYPES and norm_ct != "application/octet-stream":
        raise ImageValidationError(
            f"Unsupported content type '{norm_ct}'. Supported: {sorted(SUPPORTED_CONTENT_TYPES)}",
            status_code=415,
        )

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(image_bytes)) as img:
            fmt = (img.format or "").upper()
            width, height = img.size
            if width <= 0 or height <= 0:
                raise ImageValidationError("Image has invalid dimensions.", status_code=400)
            fmt_to_suffix = {
                "PNG": ".png",
                "JPEG": ".jpg",
                "JPG": ".jpg",
                "BMP": ".bmp",
                "WEBP": ".webp",
                "TIFF": ".tiff",
            }
            detected_suffix = fmt_to_suffix.get(fmt)
            if not detected_suffix:
                raise ImageValidationError(
                    f"Unsupported decoded image format '{fmt}'.",
                    status_code=415,
                )
            return suffix or detected_suffix
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError(f"Invalid or corrupted image file: {exc}", status_code=400) from exc


def get_reader() -> Any:
    """Return a cached EasyOCR Reader initialized on CPU."""
    global _READER
    if _READER is None:
        import easyocr

        _READER = easyocr.Reader(OCR_LANGUAGES, gpu=OCR_GPU, verbose=False)
    return _READER


def load_image_bgr(image_source: str | Path | np.ndarray) -> np.ndarray:
    """Load an image safely as an OpenCV BGR array with clear error handling."""
    if isinstance(image_source, np.ndarray):
        if image_source.size == 0:
            raise ValueError("Provided NumPy image array is empty.")
        return image_source

    path = Path(image_source)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported image format '{path.suffix}'. "
            f"Supported formats: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    try:
        with Image.open(path) as pil_img:
            rgb = pil_img.convert("RGB")
            return cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
    except Exception as exc:
        raise ValueError(f"Could not read image file '{path.name}': {exc}") from exc


def _bbox_to_rect(bbox: list[list[float]]) -> list[int]:
    """Convert EasyOCR 4-point polygon into [x_min, y_min, x_max, y_max] ints."""
    xs = [point[0] for point in bbox]
    ys = [point[1] for point in bbox]
    return [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]


def _split_band_into_columns(
    band: list[tuple[Any, str, float, list[int]]],
) -> list[tuple[Any, str, float, list[int]]]:
    """Read multi-line side-by-side layout blocks (e.g. Bill To / Ship To) column-first."""
    if len(band) < 4:
        return sorted(band, key=lambda x: (x[3][1] // 18, x[3][0]))

    xs_sorted = sorted(band, key=lambda x: x[3][0])
    # Collect candidate x gaps across the band where no box straddles the midpoint
    edges = sorted({r[3][0] for r in band} | {r[3][2] for r in band})
    best_split = None
    best_gap = 0
    for i in range(len(edges) - 1):
        mid = (edges[i] + edges[i + 1]) / 2.0
        gap = edges[i + 1] - edges[i]
        if gap < 90:
            continue
        if any(r[3][0] < mid < r[3][2] for r in band):
            continue
        left = [r for r in band if r[3][2] <= mid]
        right = [r for r in band if r[3][0] >= mid]
        if not left or not right:
            continue
        left_lines = {r[3][1] // 18 for r in left}
        right_lines = {r[3][1] // 18 for r in right}
        if len(left_lines) < 2 or len(right_lines) < 2:
            continue
        # Keep Key: Value forms together when the left column is mostly standalone ':' labels
        left_by_line: dict[int, list[str]] = {}
        for r in sorted(left, key=lambda x: (x[3][1] // 18, x[3][0])):
            left_by_line.setdefault(r[3][1] // 18, []).append(str(r[1]).strip())
        label_only_lines = sum(
            1
            for tokens in left_by_line.values()
            if (
                " ".join(tokens).rstrip().endswith((":", "="))
                or is_standalone_field_label(" ".join(tokens)) is not None
            )
        )
        if label_only_lines / max(1, len(left_by_line)) >= 0.70:
            continue
        if gap > best_gap:
            best_gap = gap
            best_split = mid

    if best_split is None:
        return sorted(band, key=lambda x: (x[3][1] // 18, x[3][0]))

    left = [r for r in band if r[3][2] <= best_split]
    right = [r for r in band if r[3][0] >= best_split]
    return _split_band_into_columns(left) + _split_band_into_columns(right)


def _sort_reading_order(raw_results: list[tuple[Any, str, float]]) -> list[tuple[Any, str, float]]:
    """Sort OCR detections top-to-bottom, splitting multi-line side-by-side columns."""
    if not raw_results:
        return []

    enriched = [(bbox, text, conf, _bbox_to_rect(bbox)) for bbox, text, conf in raw_results]
    by_y = sorted(enriched, key=lambda x: (x[3][1], x[3][0]))

    bands: list[list[tuple[Any, str, float, list[int]]]] = []
    curr_band: list[tuple[Any, str, float, list[int]]] = [by_y[0]]
    band_max_y = by_y[0][3][3]

    for item in by_y[1:]:
        if item[3][1] > band_max_y + 18:
            bands.append(curr_band)
            curr_band = [item]
            band_max_y = item[3][3]
        else:
            curr_band.append(item)
            band_max_y = max(band_max_y, item[3][3])
    bands.append(curr_band)

    ordered_enriched: list[tuple[Any, str, float, list[int]]] = []
    for band in bands:
        ordered_enriched.extend(_split_band_into_columns(band))

    return [(bbox, text, conf) for bbox, text, conf, _ in ordered_enriched]


def _rect_iou(a: list[int], b: list[int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / min(area_a, area_b)


def _has_value_near_label(lbl_rect: list[int], all_rects: list[list[int]]) -> bool:
    lbl_h = max(14, lbl_rect[3] - lbl_rect[1])
    lbl_mid_y = (lbl_rect[1] + lbl_rect[3]) / 2.0
    for r in all_rects:
        if r == lbl_rect:
            continue
        r_mid_y = (r[1] + r[3]) / 2.0
        r_h = max(14, r[3] - r[1])
        same_row = abs(r_mid_y - lbl_mid_y) <= max(lbl_h, r_h) * 0.65
        if same_row and -5 <= (r[0] - lbl_rect[2]) <= 340:
            return True
        v_gap = r[1] - lbl_rect[3]
        h_overlap = min(lbl_rect[2], r[2]) - max(lbl_rect[0], r[0])
        if -6 <= v_gap <= max(46, int(lbl_h * 1.7)) and (h_overlap > 0 or abs(r[0] - lbl_rect[0]) <= 55):
            return True
    return False


def _recover_missed_numeric_rois(
    image_bgr: np.ndarray,
    raw_results: list[tuple[Any, str, float]],
    ocr_reader: Any,
) -> list[tuple[Any, str, float]]:
    """Run targeted 2x upscaled ROI OCR below/beside empty numeric PII labels."""
    img_h, img_w = image_bgr.shape[:2]
    all_rects = [_bbox_to_rect(item[0]) for item in raw_results]
    augmented = list(raw_results)

    for bbox, text, _ in raw_results:
        cleaned = str(text).strip()
        kind = is_standalone_field_label(cleaned)
        if kind not in NUMERIC_LABEL_TO_CANONICAL:
            continue
        lbl_rect = _bbox_to_rect(bbox)
        if _has_value_near_label(lbl_rect, all_rects):
            continue

        lbl_h = max(16, lbl_rect[3] - lbl_rect[1])
        roi_x1 = max(0, lbl_rect[0] - 12)
        roi_y1 = max(0, lbl_rect[1] - 6)
        roi_x2 = min(img_w, lbl_rect[2] + 320)
        roi_y2 = min(img_h, lbl_rect[3] + max(48, lbl_h * 2))
        if roi_x2 <= roi_x1 + 10 or roi_y2 <= roi_y1 + 10:
            continue

        roi = image_bgr[roi_y1:roi_y2, roi_x1:roi_x2]
        roi_2x = cv2.resize(roi, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        roi_results = ocr_reader.readtext(roi_2x, detail=1, paragraph=False)

        for r_bbox, r_text, r_conf in roi_results:
            r_clean = str(r_text).strip()
            if not r_clean or float(r_conf) < 0.25:
                continue
            mapped_bbox = [
                [pt[0] / 2.0 + roi_x1, pt[1] / 2.0 + roi_y1]
                for pt in r_bbox
            ]
            mapped_rect = _bbox_to_rect(mapped_bbox)
            if any(_rect_iou(mapped_rect, existing) >= 0.45 for existing in all_rects):
                continue
            augmented.append((mapped_bbox, r_clean, float(r_conf)))
            all_rects.append(mapped_rect)

    return augmented


def extract_text(
    image_source: str | Path | np.ndarray,
    reader: Any = None,
    enable_roi_recovery: bool = True,
) -> list[dict[str, Any]]:
    """Run EasyOCR on an image and return normalized OCR segment records."""
    image_bgr = load_image_bgr(image_source)
    ocr_reader = reader or get_reader()

    raw_results = ocr_reader.readtext(image_bgr, detail=1, paragraph=False)
    if enable_roi_recovery and raw_results:
        raw_results = _recover_missed_numeric_rois(image_bgr, raw_results, ocr_reader)

    ordered = _sort_reading_order(raw_results)

    segments: list[dict[str, Any]] = []
    for raw_bbox, text, confidence in ordered:
        cleaned_text = str(text).strip()
        if not cleaned_text:
            continue

        int_bbox = [[int(round(pt[0])), int(round(pt[1]))] for pt in raw_bbox]
        segments.append(
            {
                "segment_index": len(segments),
                "text": cleaned_text,
                "bbox": int_bbox,
                "rect": _bbox_to_rect(int_bbox),
                "confidence": round(float(confidence), 4),
            }
        )

    return segments


def draw_bounding_boxes(
    image_source: str | Path | np.ndarray,
    segments: list[dict[str, Any]],
) -> Image.Image:
    """Return an RGB Pillow image showing OCR bounding boxes and segment IDs."""
    image_bgr = load_image_bgr(image_source)
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)

    for seg in segments:
        x1, y1, x2, y2 = seg["rect"]
        conf = seg["confidence"]
        color = (22, 163, 74) if conf >= 0.50 else (217, 119, 6)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        tag = f"#{seg['segment_index']} ({conf:.2f})"
        draw.text((x1, max(0, y1 - 14)), tag, fill=color)

    return pil_img
