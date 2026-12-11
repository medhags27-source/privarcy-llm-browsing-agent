"""OCR tests: use the repo's real OCR siblings when they import, else fall back to test stand-ins.

The real EasyOCRDetector, OCRPIIBridge and redactor live next to ocr_pipeline.py. The stand-ins in
tests/ocr/fakes are only used where those modules (or easyocr/cv2) are not importable."""
import importlib
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]            # repository root (contains backend/ and ml/)
sys.path.insert(0, str(ROOT))
PACKAGE = "ml.pii_detector.ocr"


def _ensure(name):
    full = f"{PACKAGE}.{name}"
    try:
        importlib.import_module(full)
    except ImportError:
        sys.modules.pop(full, None)
        spec = importlib.util.spec_from_file_location(full, Path(__file__).parent / "fakes" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[full] = module
        spec.loader.exec_module(module)


for _name in ("easyocr_detector", "pii_bridge", "redactor"):
    _ensure(_name)
