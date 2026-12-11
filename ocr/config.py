"""Configuration constants for the integrated OCR + Visual PII Redaction package.

Reuses the single authoritative REDACT / WARN / IGNORE policy from
`backend.pii_policy` rather than duplicating policy rules.
"""

from backend.pii_policy import (
    IGNORE,
    PII_POLICY,
    REDACT,
    WARN,
    get_pii_action,
)

# CPU execution by default; EasyOCR continues working even when no GPU exists.
OCR_LANGUAGES = ["en"]
OCR_GPU = False

# Confidence thresholds (0.0 to 1.0):
# Segments below MIN_CONFIDENCE are flagged as low-confidence / uncertain.
MIN_CONFIDENCE = 0.35

# Upload validation bounds
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"}
SUPPORTED_CONTENT_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/bmp",
    "image/webp",
    "image/tiff",
}

# Visual redaction settings
DEFAULT_PADDING_PX = 8
DEFAULT_BLUR_KERNEL = 35
PIXEL_DARK_THRESHOLD = 45
MIN_MASK_DARK_RATIO = 0.90

__all__ = [
    "DEFAULT_BLUR_KERNEL",
    "DEFAULT_PADDING_PX",
    "IGNORE",
    "MAX_IMAGE_BYTES",
    "MIN_CONFIDENCE",
    "MIN_MASK_DARK_RATIO",
    "OCR_GPU",
    "OCR_LANGUAGES",
    "PII_POLICY",
    "PIXEL_DARK_THRESHOLD",
    "REDACT",
    "SUPPORTED_CONTENT_TYPES",
    "SUPPORTED_EXTENSIONS",
    "WARN",
    "get_pii_action",
]
