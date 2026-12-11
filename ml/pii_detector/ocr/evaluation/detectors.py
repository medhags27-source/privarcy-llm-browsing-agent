"""Detector interface for the evaluation.

Everything in the pipeline depends only on:

    detect(text: str) -> list[tuple[int, int, str]]    # (start, end_exclusive, TYPE)

so the regex mock and Medha's detector are interchangeable with one flag.
"""
import re

# --- 1. Regex mock (mirrors test_verified_pipeline.py: email, 10-digit phone, card-like digits) ---
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<!\d)\d{10}(?!\d)")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){13,16}(?!\d)")


def detect_regex(text):
    spans = []
    for rx, kind in ((_EMAIL, "EMAIL"), (_PHONE, "PHONE"), (_CARD, "CARD")):
        spans += [(m.start(), m.end(), kind) for m in rx.finditer(text)]
    return sorted(spans)


# --- 2. Medha's detector, wrapped behind the same interface ---
# Her function: detect_all_pii(text) -> [{"type","start","end","source"}, ...], end exclusive.
# Importing backend/main.py may start the whole FastAPI app; if so, ask her to move the
# detection code into a plain module and change the import below.
_LABEL_MAP = {
    "EMAIL": "EMAIL", "PHONE": "PHONE", "CARD": "CARD", "CREDIT_CARD": "CARD",
    "first_name": "NAME", "last_name": "NAME", "PERSON": "NAME", "NAME": "NAME",
    "ADDRESS": "ADDRESS", "GPE": "ADDRESS", "LOC": "ADDRESS",
}


_MEDHA = None


def _load_detect_all_pii():
    """Locate backend/main.py instead of assuming the working directory.

    Search order: $MEDHA_BACKEND_ROOT, then every parent of this file, then the current
    directory and its parents. The first folder that contains backend/main.py goes on sys.path.
    If her backend lives in a different checkout, set MEDHA_BACKEND_ROOT to that folder."""
    global _MEDHA
    if _MEDHA is not None:
        return _MEDHA
    import importlib
    import os
    import sys
    from pathlib import Path

    candidates = []
    if os.environ.get("MEDHA_BACKEND_ROOT"):
        candidates.append(Path(os.environ["MEDHA_BACKEND_ROOT"]))
    candidates += list(Path(__file__).resolve().parents) + [Path.cwd(), *Path.cwd().parents]
    for root in candidates:
        if (root / "backend" / "main.py").is_file():
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            break
    else:
        raise ImportError("Could not find backend/main.py. Set MEDHA_BACKEND_ROOT to the folder "
                          "that contains the 'backend' directory.")
    _MEDHA = importlib.import_module("backend.main").detect_all_pii
    return _MEDHA


def detect_medha(text):
    spans = []
    for d in _load_detect_all_pii()(text):
        kind = _LABEL_MAP.get(d["type"], str(d["type"]).upper())
        spans.append((int(d["start"]), int(d["end"]), kind))
    return sorted(spans)


DETECTORS = {"regex": detect_regex, "medha": detect_medha}
