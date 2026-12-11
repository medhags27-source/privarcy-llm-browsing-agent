"""OCR-specific context-aware numeric normalization and label refinement layer.

Sits cleanly between EasyOCR text reconstruction and visual redaction WITHOUT
modifying the underlying production Regex + spaCy NER + Context-Guard rules or
weakening `backend.pii_policy`.
"""

import re
from typing import Any

from backend.pii_policy import REDACT, WARN, get_pii_action
from ml.pii_detector.address_guard import has_address_cue, is_measurement_false_positive

# Strict 1-to-1 digit confusion map (never alters string length / offsets).
_NUMERIC_CONFUSABLE_TRANS = str.maketrans({
    "o": "0",
    "O": "0",
    "I": "1",
    "l": "1",
    "|": "1",
})

# Explicit field-label patterns. Order puts more specific labels first.
_LABEL_KINDS: list[tuple[str, re.Pattern[str]]] = [
    (
        "company_label",
        re.compile(
            r"\b(?:company\s*name|company|employer|organi[sz]ation|merchant|vendor|seller|business\s*name)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "person_name_label",
        re.compile(
            r"\b(?:full\s*name|card\s*holder\s*name|cardholder\s*name|cardholder|"
            r"customer\s*name|holder\s*name|applicant\s*name|recipient\s*name|"
            r"patient\s*name|first\s*name|last\s*name|name)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "dob_label",
        re.compile(r"\b(?:date\s+of\s+birth|birth\s*date|dob)\b", re.IGNORECASE),
    ),
    (
        "card_expiry_label",
        re.compile(
            r"\b(?:expiry\s*date|expiration\s*date|exp(?:iry)?\s*date|valid\s*(?:thru|until)|expiry|exp)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "aadhaar_label",
        re.compile(
            r"\b(?:aadhaar\s*(?:no\.?|number|id)?|aadhar\s*(?:no\.?|number|id)?|"
            r"synthetic\s*id\s*(?:no\.?|number)?|uid|id\s*number)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "phone_label",
        re.compile(
            r"\b(?:mobile\s*(?:no\.?|number)?|phone\s*(?:no\.?|number)?|"
            r"telephone|tel|contact\s*(?:no\.?|number))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "postcode_label",
        re.compile(
            r"\b(?:postal\s*code|postcode|pin\s*code|pincode|zip\s*code|zip)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "card_label",
        re.compile(r"\b(?:card\s*(?:no\.?|number)|credit\s*card|debit\s*card)\b", re.IGNORECASE),
    ),
    (
        "cvv_label",
        re.compile(r"\b(?:cvv|cvc|csc|security\s*code)\b", re.IGNORECASE),
    ),
]

NUMERIC_LABEL_TO_CANONICAL: dict[str, str] = {
    "phone_label": "phone_number",
    "aadhaar_label": "aadhaar",
    "postcode_label": "postcode",
    "card_label": "credit_debit_card",
    "cvv_label": "cvv",
}

_NUMERIC_VALIDATORS: dict[str, re.Pattern[str]] = {
    "phone_number": re.compile(
        r"^(?:\+\d{1,3}[-\s]?)?(?:\(?\d{3}\)?[-\s]?\d{3}[-\s]?\d{4}|[6-9]\d{9}|[6-9]\d{4}[-\s]?\d{5})$"
    ),
    "aadhaar": re.compile(r"^\d{4}[\s-]?\d{4}[\s-]?\d{4}$"),
    "postcode": re.compile(r"^(?:\d{5,6}|\d{5}-\d{4})$"),
    "credit_debit_card": re.compile(r"^(?:\d{4}[\s-]?){3}\d{4}$"),
    "cvv": re.compile(r"^\d{3,4}$"),
}

_EXPIRY_VALUE_PATTERN = re.compile(r"^(?:0[1-9]|1[0-2])\s*/\s*(?:\d{2}|\d{4})$")

_CORPORATE_ENTITY_CUES = re.compile(
    r"\b(?:inc|ltd|limited|llc|llp|corp|corporation|pvt|gmbh|plc|bank|"
    r"technologies|systems|solutions|industries|enterprises|services|"
    r"consulting|studios|labs|holdings|partners|associates|hub|co)\b",
    re.IGNORECASE,
)

_DOCUMENT_HEADING_CUES = re.compile(
    r"\b(?:document|invoice|receipt|slip|certificate|summary|report|"
    r"statement|playground|template|confirmation|placeholder|placeholders|"
    r"testing\s+only|test\s+data|sample|identity\s+card|tax\s+invoice|"
    r"payment\s+slip)\b",
    re.IGNORECASE,
)

_STRUCTURAL_HEADING_NAME_TOKENS = frozenset({
    "synthetic",
    "identity",
    "document",
    "invoice",
    "receipt",
    "slip",
    "certificate",
    "summary",
    "report",
    "statement",
    "playground",
    "template",
    "confirmation",
    "placeholder",
    "placeholders",
    "sample",
    "payment",
    "tax",
    "card",
    "ocr",
    "pii",
    "redaction",
})

_NON_VALUE_DISCLAIMER_CUES = re.compile(
    r"\b(?:all\s+values|synthetic|placeholders?|do\s+not\s+use|not\s+real|for\s+ocr)\b",
    re.IGNORECASE,
)

_OCR_STREET_LINE_PATTERN = re.compile(
    r"\b(?P<addr>\d+[A-Za-z]?(?:,\s*|\s+)[A-Za-z0-9][A-Za-z0-9\s.'-]{1,40}?"
    r"\b(?:Street|St|Road|Rd|Avenue|Ave|Lane|Ln|Drive|Dr|Way|Boulevard|Blvd|"
    r"Block|Sector|Layout|Nagar|Colony|Marg|Chowk|Cross|Main))\b",
    re.IGNORECASE,
)

_PARTY_HEADER_PATTERN = re.compile(
    r"^\s*(?:bill\s+to|billed\s+to|ship\s+to|deliver\s+to|consignee|recipient)\s*:?\s*$",
    re.IGNORECASE,
)

_CAPITALISED_PERSON_PATTERN = re.compile(r"^[A-Z][a-z]{1,24}(?:\s+[A-Z][a-z]{1,24}){1,2}$")

_PROPAGATE_REDACT_TYPES = {
    "first_name",
    "last_name",
    "full_name",
    "person_name",
    "email",
    "phone_number",
    "street_address",
    "postcode",
    "aadhaar",
    "credit_debit_card",
    "unique_id",
    "date_of_birth",
}

_PROPAGATE_WARN_TYPES = {
    "city",
    "company_name",
    "country",
    "state",
}


def classify_field_label(text: str) -> str | None:
    """Return canonical field-label kind if `text` matches an explicit form label."""
    cleaned = text.strip()
    if not cleaned:
        return None
    for kind, pattern in _LABEL_KINDS:
        if pattern.search(cleaned):
            return kind
    return None


def _line_height(rect: list[int]) -> int:
    return max(14, int(rect[3]) - int(rect[1]))


def _mid_y(rect: list[int]) -> float:
    return (rect[1] + rect[3]) / 2.0


def _same_row(a_rect: list[int], b_rect: list[int]) -> bool:
    tol = max(_line_height(a_rect), _line_height(b_rect)) * 0.65
    return abs(_mid_y(a_rect) - _mid_y(b_rect)) <= tol


def _horiz_overlap(a_rect: list[int], b_rect: list[int]) -> int:
    return max(0, min(a_rect[2], b_rect[2]) - max(a_rect[0], b_rect[0]))


def is_standalone_field_label(seg_text: str) -> str | None:
    """Return field-label kind only when `seg_text` is a standalone label without an inline value."""
    s = seg_text.strip()
    if not s:
        return None
    if ":" in s or "=" in s:
        _, tail = re.split(r"[:=]", s, maxsplit=1)
        if tail.strip():
            return None
    if re.search(r"\d", s):
        return None
    kind = classify_field_label(s)
    if kind is None:
        return None
    return kind if (s.endswith(":") or len(s.split()) <= 4) else None


def _is_label_candidate(seg_text: str) -> bool:
    return is_standalone_field_label(seg_text) is not None


def _group_label_runs(segment_mappings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Combine multi-segment labels on the same row (e.g. 'Cardholder' + 'Name:')."""
    groups: list[dict[str, Any]] = []
    i = 0
    while i < len(segment_mappings):
        curr = segment_mappings[i]
        combined_text = curr["text"]
        combined_rect = list(curr["rect"])
        end_idx = i
        j = i + 1
        while j < len(segment_mappings) and j <= i + 2:
            nxt = segment_mappings[j]
            if not _same_row(combined_rect, nxt["rect"]):
                break
            gap = nxt["rect"][0] - combined_rect[2]
            if gap < -5 or gap > 36:
                break
            candidate = f"{combined_text} {nxt['text']}"
            if is_standalone_field_label(candidate) is not None and (
                nxt["text"].strip().endswith(":")
                or (curr["text"].isupper() and nxt["text"].isupper())
            ):
                combined_text = candidate
                combined_rect = [
                    min(combined_rect[0], nxt["rect"][0]),
                    min(combined_rect[1], nxt["rect"][1]),
                    max(combined_rect[2], nxt["rect"][2]),
                    max(combined_rect[3], nxt["rect"][3]),
                ]
                end_idx = j
                j += 1
                if nxt["text"].strip().endswith(":"):
                    break
            else:
                break

        kind = classify_field_label(combined_text)
        if kind and (_is_label_candidate(combined_text) or end_idx > i):
            groups.append({
                "kind": kind,
                "label_text": combined_text.strip(),
                "rect": combined_rect,
                "start": segment_mappings[i]["start"],
                "end": segment_mappings[end_idx]["end"],
                "segment_indices": [segment_mappings[k]["segment_index"] for k in range(i, end_idx + 1)],
            })
            i = end_idx + 1
        else:
            i += 1
    return groups


def associate_fields_with_segments(
    segment_mappings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Associate explicit OCR field labels with their adjacent value segments."""
    if not segment_mappings:
        return {"labels": [], "segment_to_label": {}, "label_to_segments": {}}

    labels = _group_label_runs(segment_mappings)
    label_seg_indices = {idx for lbl in labels for idx in lbl["segment_indices"]}

    segment_to_label: dict[int, dict[str, Any]] = {}
    label_to_segments: dict[int, list[dict[str, Any]]] = {idx: [] for idx in range(len(labels))}

    for lbl_idx, lbl in enumerate(labels):
        lbl_rect = lbl["rect"]
        lbl_h = _line_height(lbl_rect)

        row_matches: list[dict[str, Any]] = []
        for seg in segment_mappings:
            if seg["segment_index"] in label_seg_indices:
                continue
            s_rect = seg["rect"]
            if _same_row(lbl_rect, s_rect):
                x_gap = s_rect[0] - lbl_rect[2]
                if -5 <= x_gap <= 340:
                    row_matches.append(seg)

        if row_matches:
            row_matches.sort(key=lambda s: s["rect"][0])
            kept: list[dict[str, Any]] = []
            for seg in row_matches:
                if kept and (seg["rect"][0] - kept[-1]["rect"][2]) > 90:
                    break
                kept.append(seg)
            for seg in kept:
                segment_to_label[seg["segment_index"]] = lbl
                label_to_segments[lbl_idx].append(seg)
            continue

        stacked_candidates: list[dict[str, Any]] = []
        for seg in segment_mappings:
            if seg["segment_index"] in label_seg_indices:
                continue
            s_rect = seg["rect"]
            v_gap = s_rect[1] - lbl_rect[3]
            if -6 <= v_gap <= max(46, int(lbl_h * 1.7)):
                if _horiz_overlap(lbl_rect, s_rect) > 0 or abs(s_rect[0] - lbl_rect[0]) <= 55:
                    stacked_candidates.append(seg)

        if stacked_candidates:
            stacked_candidates.sort(key=lambda s: (s["rect"][1], s["rect"][0]))
            first_y = _mid_y(stacked_candidates[0]["rect"])
            same_value_row = [
                s for s in stacked_candidates
                if abs(_mid_y(s["rect"]) - first_y) <= max(16, lbl_h * 0.7)
            ]
            for seg in same_value_row:
                if _NON_VALUE_DISCLAIMER_CUES.search(seg["text"]):
                    continue
                segment_to_label[seg["segment_index"]] = lbl
                label_to_segments[lbl_idx].append(seg)

    return {
        "labels": labels,
        "segment_to_label": segment_to_label,
        "label_to_segments": label_to_segments,
    }


def _try_normalize_numeric_value(raw_value: str, canonical_type: str) -> tuple[str | None, bool]:
    """Conservatively normalize O/0 and I/l/1 inside an explicitly numeric PII field."""
    validator = _NUMERIC_VALIDATORS.get(canonical_type)
    if validator is None:
        return None, False

    stripped = raw_value.strip()
    if not stripped:
        return None, False

    if validator.match(stripped):
        return raw_value, False

    non_sep = re.sub(r"[\s+\-()]", "", stripped)
    if not non_sep or not re.fullmatch(r"[0-9oOIl|]+", non_sep):
        return None, False
    if not re.search(r"\d", non_sep):
        return None, False

    translated = raw_value.translate(_NUMERIC_CONFUSABLE_TRANS)
    if validator.match(translated.strip()):
        return translated, translated != raw_value
    return None, False


def _line_slice_around(text: str, start: int, end: int) -> tuple[int, int, str]:
    ls = text.rfind("\n", 0, start)
    ls = 0 if ls == -1 else ls + 1
    le = text.find("\n", end)
    le = len(text) if le == -1 else le
    return ls, le, text[ls:le]


def normalize_numeric_ocr_fields(
    reconstructed_text: str,
    segment_mappings: list[dict[str, Any]] | None = None,
    check_missing_fields: bool = True,
) -> dict[str, Any]:
    """Normalize O/0 & I/l/1 ONLY inside verified numeric PII fields while keeping exact offsets."""
    if not reconstructed_text:
        return {
            "original_text": "",
            "normalized_text": "",
            "numeric_candidates": [],
            "normalization_audit": [],
            "field_issues": [],
        }

    chars = list(reconstructed_text)
    numeric_candidates: list[dict[str, Any]] = []
    normalization_audit: list[dict[str, Any]] = []
    field_issues: list[dict[str, Any]] = []
    covered_spans: list[tuple[int, int]] = []

    def _add_candidate(start: int, end: int, canonical: str, label_text: str, seg_indices: list[int], boxes: list[list[int]]) -> None:
        raw_val = reconstructed_text[start:end]
        norm_val, changed = _try_normalize_numeric_value(raw_val, canonical)
        if norm_val is not None:
            if len(norm_val) == (end - start):
                chars[start:end] = list(norm_val)
            covered_spans.append((start, end))
            numeric_candidates.append({
                "type": canonical,
                "start": start,
                "end": end,
                "field_label": label_text,
                "segment_indices": seg_indices,
                "boxes": boxes,
                "normalization_applied": changed,
                "action": get_pii_action(canonical),
            })
            normalization_audit.append({
                "field_label": label_text,
                "expected_type": canonical,
                "segment_indices": seg_indices,
                "normalization_applied": changed,
                "format_valid": True,
                "ambiguous": False,
            })
        else:
            normalization_audit.append({
                "field_label": label_text,
                "expected_type": canonical,
                "segment_indices": seg_indices,
                "normalization_applied": False,
                "format_valid": False,
                "ambiguous": True,
            })
            if check_missing_fields:
                field_issues.append({
                    "field_label": label_text,
                    "expected_type": canonical,
                    "status": "ambiguous_numeric_value",
                    "reason": f"Value near numeric field '{label_text}' failed {canonical} format validation.",
                    "boxes": boxes,
                })

    if segment_mappings:
        assoc = associate_fields_with_segments(segment_mappings)
        labels = assoc["labels"]
        label_to_segments = assoc["label_to_segments"]

        for lbl_idx, lbl in enumerate(labels):
            kind = lbl["kind"]
            canonical = NUMERIC_LABEL_TO_CANONICAL.get(kind)
            if canonical is None:
                continue
            segs = label_to_segments.get(lbl_idx, [])
            if not segs:
                if check_missing_fields:
                    field_issues.append({
                        "field_label": lbl["label_text"],
                        "expected_type": canonical,
                        "status": "missing_numeric_value",
                        "reason": f"Expected {canonical} value for '{lbl['label_text']}' was missing or unreadable.",
                        "boxes": [lbl["rect"]],
                    })
                continue

            val_start = segs[0]["start"]
            val_end = segs[-1]["end"]
            boxes = [list(s["rect"]) for s in segs]
            seg_indices = [s["segment_index"] for s in segs]
            _add_candidate(val_start, val_end, canonical, lbl["label_text"], seg_indices, boxes)

    inline_numeric_pattern = re.compile(
        r"(?P<label>\b(?:mobile\s*(?:no\.?|number)?|phone\s*(?:no\.?|number)?|tel|"
        r"aadhaar\s*(?:no\.?|number|id)?|aadhar\s*(?:no\.?|number|id)?|"
        r"synthetic\s*id\s*(?:no\.?|number)?|"
        r"postal\s*code|postcode|pin\s*code|pincode|zip\s*code|zip|"
        r"card\s*(?:no\.?|number)|cvv|cvc)\b)[ \t]*[:#=-][ \t]*(?P<val>[^\n]+)",
        re.IGNORECASE,
    )
    for match in inline_numeric_pattern.finditer(reconstructed_text):
        v_start = match.start("val")
        v_end = match.end("val")
        while v_end > v_start and reconstructed_text[v_end - 1].isspace():
            v_end -= 1
        if v_end <= v_start:
            continue
        if any(v_start < ce and v_end > cs for cs, ce in covered_spans):
            continue
        lbl_text = match.group("label").strip()
        kind = classify_field_label(lbl_text)
        canonical = NUMERIC_LABEL_TO_CANONICAL.get(kind or "")
        if canonical is None:
            continue
        _add_candidate(v_start, v_end, canonical, lbl_text, [], [])

    normalized_text = "".join(chars)
    assert len(normalized_text) == len(reconstructed_text)
    return {
        "original_text": reconstructed_text,
        "normalized_text": normalized_text,
        "numeric_candidates": numeric_candidates,
        "normalization_audit": normalization_audit,
        "field_issues": field_issues,
    }


def _find_associated_label_for_span(
    text: str,
    start: int,
    end: int,
    segment_mappings: list[dict[str, Any]] | None,
) -> tuple[str | None, str | None, list[list[int]]]:
    """Find an explicit OCR field label paired with `[start:end]` via bbox or line prefix."""
    matched_boxes: list[list[int]] = []

    if segment_mappings:
        assoc = associate_fields_with_segments(segment_mappings)
        seg_to_lbl = assoc["segment_to_label"]
        overlapping_segs = [
            seg for seg in segment_mappings
            if seg["start"] < end and seg["end"] > start
        ]
        matched_boxes = [list(seg["rect"]) for seg in overlapping_segs]
        for seg in overlapping_segs:
            lbl = seg_to_lbl.get(seg["segment_index"])
            if lbl is not None:
                return lbl["kind"], lbl["label_text"], matched_boxes

    line_start, _, _ = _line_slice_around(text, start, end)
    prefix = text[line_start:start]
    if ":" in prefix or "=" in prefix or "#" in prefix or "-" in prefix:
        parts = re.split(r"[:#=-]", prefix)
        label_part = parts[-2] if len(parts) >= 2 else prefix
        kind = classify_field_label(label_part)
        if kind:
            return kind, label_part.strip(), matched_boxes
    elif prefix.strip():
        kind = classify_field_label(prefix.strip())
        if kind in {"dob_label", "card_expiry_label", "person_name_label"}:
            return kind, prefix.strip(), matched_boxes

    if not segment_mappings and line_start > 1:
        prev_line_end = line_start - 1
        prev_line_start = text.rfind("\n", 0, prev_line_end)
        prev_line_start = 0 if prev_line_start == -1 else prev_line_start + 1
        prev_line = text[prev_line_start:prev_line_end].strip()
        if prev_line and len(prev_line.split()) <= 4:
            kind = classify_field_label(prev_line)
            if kind in {"dob_label", "card_expiry_label", "person_name_label"}:
                return kind, prev_line, matched_boxes

    return None, None, matched_boxes


def is_generic_document_heading(
    text: str,
    start: int,
    end: int,
    label_kind: str | None,
) -> bool:
    """Return True only when a spacy `company_name` is clearly a generic document/field heading."""
    span_text = text[start:end].strip()
    if not span_text:
        return False

    if label_kind == "company_label":
        return False

    if _CORPORATE_ENTITY_CUES.search(span_text):
        return False

    _, _, line_text = _line_slice_around(text, start, end)
    if _CORPORATE_ENTITY_CUES.search(line_text):
        return False

    if span_text.endswith(":") or classify_field_label(span_text) is not None:
        return True

    if _DOCUMENT_HEADING_CUES.search(span_text) or _DOCUMENT_HEADING_CUES.search(line_text):
        return True

    return False


def is_generic_heading_name_false_positive(
    text: str,
    start: int,
    end: int,
    label_kind: str | None,
) -> bool:
    """Return True only when a name span inside a document-title line is a heading word."""
    if label_kind == "person_name_label":
        return False

    span_text = text[start:end].strip()
    if not span_text:
        return False

    tokens = re.findall(r"[A-Za-z]+", span_text.lower())
    if not tokens or not all(tok in _STRUCTURAL_HEADING_NAME_TOKENS for tok in tokens):
        return False

    _, _, line_text = _line_slice_around(text, start, end)
    if re.search(
        r"\b(?:full\s*name|first\s*name|last\s*name|name|customer|patient|recipient)\s*[:=-]",
        line_text,
        re.IGNORECASE,
    ):
        return False

    return bool(_DOCUMENT_HEADING_CUES.search(line_text))


def refine_ocr_detections(
    reconstructed_text: str,
    normalized_text: str,
    raw_detections: list[dict[str, Any]],
    segment_mappings: list[dict[str, Any]] | None = None,
    numeric_candidates: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Apply OCR-specific context-aware refinements while retaining full evidence."""
    refined: list[dict[str, Any]] = []

    for item in raw_detections:
        start = int(item["start"])
        end = int(item["end"])
        orig_type = str(item["type"]).strip().lower()
        source = str(item["source"])
        span_text = normalized_text[start:end].strip()

        label_kind, field_label, boxes = _find_associated_label_for_span(
            normalized_text, start, end, segment_mappings
        )

        updated = dict(item)
        updated["type"] = orig_type
        updated["label"] = orig_type
        updated["action"] = get_pii_action(orig_type)

        if source == "spacy":
            if orig_type in {"first_name", "last_name", "person_name"}:
                if is_generic_heading_name_false_positive(normalized_text, start, end, label_kind):
                    continue

            elif orig_type == "company_name":
                if label_kind == "person_name_label" and not _CORPORATE_ENTITY_CUES.search(span_text):
                    updated["type"] = "person_name"
                    updated["label"] = "person_name"
                    updated["action"] = REDACT
                    updated["source"] = "spacy+ocr_context"
                    updated["context_evidence"] = {
                        "original_label": "company_name",
                        "mapped_label": "person_name",
                        "field_label": field_label,
                        "applied_action": REDACT,
                        "rule": "person_name_label_refinement",
                        "boxes": boxes,
                    }
                elif is_generic_document_heading(normalized_text, start, end, label_kind):
                    continue

            elif orig_type == "date":
                if label_kind == "dob_label":
                    updated["type"] = "date_of_birth"
                    updated["label"] = "date_of_birth"
                    updated["action"] = REDACT
                    updated["source"] = "spacy+ocr_context"
                    updated["context_evidence"] = {
                        "original_label": "date",
                        "mapped_label": "date_of_birth",
                        "field_label": field_label,
                        "applied_action": REDACT,
                        "rule": "dob_label_refinement",
                        "boxes": boxes,
                    }
                elif label_kind == "card_expiry_label" and _EXPIRY_VALUE_PATTERN.match(span_text):
                    updated["type"] = "card_expiry"
                    updated["label"] = "card_expiry"
                    updated["action"] = REDACT
                    updated["source"] = "spacy+ocr_context"
                    updated["context_evidence"] = {
                        "original_label": "date",
                        "mapped_label": "card_expiry",
                        "field_label": field_label,
                        "applied_action": REDACT,
                        "rule": "card_expiry_label_refinement",
                        "boxes": boxes,
                    }

        refined.append(updated)

    if numeric_candidates:
        for cand in numeric_candidates:
            c_start = cand["start"]
            c_end = cand["end"]
            overlaps = any(
                c_start < int(r["end"]) and c_end > int(r["start"])
                for r in refined
            )
            if overlaps:
                for r in refined:
                    if c_start < int(r["end"]) and c_end > int(r["start"]) and cand["normalization_applied"]:
                        r.setdefault("context_evidence", {
                            "original_label": r["type"],
                            "mapped_label": r["type"],
                            "field_label": cand["field_label"],
                            "applied_action": r["action"],
                            "rule": "numeric_ocr_normalization",
                            "normalization_applied": True,
                            "boxes": cand["boxes"],
                        })
                continue

            refined.append({
                "type": cand["type"],
                "label": cand["type"],
                "start": c_start,
                "end": c_end,
                "source": "ocr_context_numeric",
                "action": cand["action"],
                "context_evidence": {
                    "original_label": "none",
                    "mapped_label": cand["type"],
                    "field_label": cand["field_label"],
                    "applied_action": cand["action"],
                    "rule": "numeric_field_context_detection",
                    "normalization_applied": cand["normalization_applied"],
                    "boxes": cand["boxes"],
                },
            })

    # Expand labelled single-token name (e.g. 'Name: Rahul Sharma' where only 'Sharma' fired)
    # and add street-address / party-header / exact REDACT duplicate coverage across sections.
    for r in list(refined):
        if r["type"] in {"first_name", "last_name"} and r["action"] == REDACT:
            r_start = int(r["start"])
            r_end = int(r["end"])
            ls, _, _ = _line_slice_around(normalized_text, r_start, r_end)
            lbl_kind, _, _ = _find_associated_label_for_span(
                normalized_text, r_start, r_end, segment_mappings
            )
            if lbl_kind == "person_name_label" and r["type"] == "last_name":
                prefix_seg = normalized_text[ls:r_start]
                m_first = re.search(r"\b([A-Z][a-z]{1,24})\s+$", prefix_seg)
                if m_first:
                    f_start = ls + m_first.start(1)
                    f_end = ls + m_first.end(1)
                    if not any(f_start < int(x["end"]) and f_end > int(x["start"]) for x in refined):
                        refined.append({
                            "type": "first_name",
                            "label": "first_name",
                            "start": f_start,
                            "end": f_end,
                            "source": "ocr_context_name",
                            "action": REDACT,
                        })

    # Structured street address lines (e.g. '42, MG Road' in Bill To and Ship To)
    for m_addr in _OCR_STREET_LINE_PATTERN.finditer(normalized_text):
        a_start = m_addr.start("addr")
        a_end = m_addr.end("addr")
        span_val = normalized_text[a_start:a_end]
        if is_measurement_false_positive(span_val) or not has_address_cue(span_val):
            continue
        if any(a_start < int(x["end"]) and a_end > int(x["start"]) for x in refined):
            continue
        refined.append({
            "type": "street_address",
            "label": "street_address",
            "start": a_start,
            "end": a_end,
            "source": "ocr_context_address",
            "action": REDACT,
        })

    # Person name directly below 'Bill To:' / 'Ship To:' / 'Recipient:' header lines
    line_offset = 0
    lines = normalized_text.split("\n")
    for idx, line in enumerate(lines):
        if idx > 0 and _PARTY_HEADER_PATTERN.match(lines[idx - 1]):
            stripped = line.strip()
            if (
                _CAPITALISED_PERSON_PATTERN.match(stripped)
                and not _CORPORATE_ENTITY_CUES.search(stripped)
                and not has_address_cue(stripped)
                and not _DOCUMENT_HEADING_CUES.search(stripped)
            ):
                leading = len(line) - len(line.lstrip())
                p_start = line_offset + leading
                p_end = p_start + len(stripped)
                if not any(p_start < int(x["end"]) and p_end > int(x["start"]) for x in refined):
                    refined.append({
                        "type": "person_name",
                        "label": "person_name",
                        "start": p_start,
                        "end": p_end,
                        "source": "ocr_context_party",
                        "action": REDACT,
                    })
        line_offset += len(line) + 1

    # Propagate exact confirmed REDACT and eligible WARN values across duplicate sections (e.g. Bill To -> Ship To)
    seed_terms: list[tuple[str, str, str]] = []
    for r in refined:
        if (
            (r["action"] == REDACT and r["type"] in _PROPAGATE_REDACT_TYPES)
            or (r["action"] == WARN and r["type"] in _PROPAGATE_WARN_TYPES)
        ):
            val = normalized_text[int(r["start"]):int(r["end"])].strip()
            if len(val) >= 4:
                seed_terms.append((r["type"], val, r["action"]))

    for pii_type, val, pii_action in seed_terms:
        pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(val)}(?![A-Za-z0-9])")
        for m_dup in pattern.finditer(normalized_text):
            d_start, d_end = m_dup.start(), m_dup.end()
            if any(d_start < int(x["end"]) and d_end > int(x["start"]) for x in refined):
                continue
            refined.append({
                "type": pii_type,
                "label": pii_type,
                "start": d_start,
                "end": d_end,
                "source": "ocr_context_duplicate",
                "action": pii_action,
            })

    refined.sort(key=lambda d: (d["start"], d["end"]))
    return refined
