"""OCR and visual PII redaction package integrated with the production privacy pipeline."""

from ocr.bbox_mapper import map_detections_to_bboxes
from ocr.config import (
    DEFAULT_PADDING_PX,
    MAX_IMAGE_BYTES,
    MIN_CONFIDENCE,
    OCR_GPU,
    OCR_LANGUAGES,
    SUPPORTED_CONTENT_TYPES,
    SUPPORTED_EXTENSIONS,
)
from ocr.image_redactor import merge_boxes, redact_image, verify_pixel_masking
from ocr.ocr_context import normalize_numeric_ocr_fields, refine_ocr_detections
from ocr.ocr_engine import (
    ImageValidationError,
    draw_bounding_boxes,
    extract_text,
    load_image_bgr,
    validate_image_bytes,
)
from ocr.text_reconstruction import reconstruct_text, validate_offset_mappings

__all__ = [
    "DEFAULT_PADDING_PX",
    "ImageValidationError",
    "MAX_IMAGE_BYTES",
    "MIN_CONFIDENCE",
    "OCR_GPU",
    "OCR_LANGUAGES",
    "SUPPORTED_CONTENT_TYPES",
    "SUPPORTED_EXTENSIONS",
    "draw_bounding_boxes",
    "extract_text",
    "load_image_bgr",
    "map_detections_to_bboxes",
    "merge_boxes",
    "normalize_numeric_ocr_fields",
    "reconstruct_text",
    "redact_image",
    "refine_ocr_detections",
    "validate_image_bytes",
    "validate_offset_mappings",
    "verify_pixel_masking",
]
