
import re


_PRECEDING_DATE_CUE_SAME_CLAUSE = re.compile(
    r"\b(?:date|dated|due|dob|birth|born|expir(?:y|es|ation)|"
    r"valid\s+thru|delivery|scheduled)\b",
    re.IGNORECASE,
)

_TRAILING_DATE_CUE_SAME_CLAUSE = re.compile(
    r"^\s*(?:\(|,)?\s*(?:date|dated|due|dob|birth|born|expir(?:y|es|ation)|"
    r"valid\s+thru|delivery|scheduled)\b",
    re.IGNORECASE,
)

_STACKED_DATE_HEADER = re.compile(
    r"^\s*\(?(?:due\s*date|issue\s*date|birth\s*date|date\s+of\s+birth|dob|"
    r"expir(?:y|ation)\s*date|delivery\s*date|scheduled\s*date|invoice\s*date)\b",
    re.IGNORECASE,
)


PII_PATTERNS = {
    "EMAIL": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",

    # Indian mobile numbers
    "PHONE": r"(?<!\d)(?:\+91[-\s]?)?[6-9](?:\d{9}|\d{4}[-\s]\d{5}|\d{2}[-\s]\d{3}[-\s]\d{4})(?!\d)",

    # International numbers with an explicit + country code
    "INTERNATIONAL_PHONE": (
        r"(?<!\w)\+(?:[1-9]\d{0,2})[ -]?"
        r"(?:\(?\d{2,4}\)?[ -]?){1,2}"
        r"\d{3,4}(?!\d)"
    ),

    "CREDIT_CARD": r"\b(?:\d{4}[-\s]?){3}\d{4}\b|\b3[47]\d{2}[-\s]?\d{6}[-\s]?\d{5}\b",

    "AADHAAR_CONTEXT": (
        r"\b(?:aadhaar|aadhar)\b"
        r"(?:\s+(?:card|number|no\.?))?"
        r"\s*[:#=-]?\s*"
        r"(?:is\s+)?"
        r"(?P<number>(?<!\d)\d{4}(?:[\s-]?\d{4}){2}(?!\d))"
    ),

    "AADHAAR": r"\b\d{4}\s\d{4}\s\d{4}\b",

    # Labelled invoice, receipt, bill, and order identifiers (never triggers on Date labels)
    "INVOICE_ID_CONTEXT": (
        r"\b(?:invoice|inv\.?|bill|receipt|order|purchase[ \t]*order)"
        r"(?:[ \t]+(?:number|no\.?|id|code|ref(?:erence)?)|[ \t]*#)"
        r"[ \t]*[:#=-]?[ \t]*(?:\r?\n[ \t]*)?"
        r"(?P<id>"
        r"(?:INV|REC|BILL|ORD|PO)[-/]?[A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)*"
        r"|[A-Za-z]{2,8}[-/]\d+(?:[-/]\d+)*"
        r"|\d+(?:[-/]\d+)+"
        r"|\d{4,}"
        r")\b"
    ),

    # Explicit document-prefixed invoice/receipt/bill/order codes (e.g. INV-2024-001)
    "INVOICE_CODE": r"\b(?:INV|REC|BILL|ORD)-\d+(?:[-/]\d+)+\b",
}


DETECTION_ORDER = [
    "EMAIL",
    "PHONE",
    "INTERNATIONAL_PHONE",
    "CREDIT_CARD",
    "AADHAAR_CONTEXT",
    "AADHAAR",
    "INVOICE_ID_CONTEXT",
    "INVOICE_CODE",
]


def _has_preceding_date_qualifier(text, start):
    """Return True when the candidate span is preceded by a date-related label in the same clause."""
    line_start = text.rfind("\n", 0, start)
    line_start = 0 if line_start == -1 else line_start + 1
    raw_prefix = text[line_start:start]
    same_clause = re.split(r"[|;\t,]| {3,}", raw_prefix)[-1][-50:]
    if _PRECEDING_DATE_CUE_SAME_CLAUSE.search(same_clause):
        return True
    if not raw_prefix.strip() and line_start > 0:
        for ln in reversed(text[:line_start].splitlines()):
            if ln.strip():
                if _STACKED_DATE_HEADER.match(ln):
                    return True
                break
    return False


def _has_trailing_date_qualifier(text, end):
    """Return True when the matched ID is immediately qualified as a date."""
    line_end = text.find("\n", end)
    line_end = len(text) if line_end == -1 else line_end
    raw_suffix = text[end:line_end]
    same_clause = re.split(
        r"[|;\t]| {3,}|,\s*(?=[A-Za-z][A-Za-z\s]{1,30}[:=#])",
        raw_suffix,
        maxsplit=1,
    )[0][:40]
    if _TRAILING_DATE_CUE_SAME_CLAUSE.search(same_clause):
        return True
    if not raw_suffix.strip() and line_end < len(text):
        for ln in text[line_end + 1:].splitlines():
            if ln.strip():
                if _STACKED_DATE_HEADER.match(ln):
                    return True
                break
    return False


def detect_pii(text):
    detections = []
    occupied_ranges = []

    for pii_type in DETECTION_ORDER:
        pattern = PII_PATTERNS[pii_type]

        for match in re.finditer(pattern, text, re.IGNORECASE):

            if pii_type == "AADHAAR_CONTEXT":
                start = match.start("number")
                end = match.end("number")
                detected_value = match.group("number")
                output_type = "AADHAAR"
            elif pii_type == "INVOICE_ID_CONTEXT":
                start = match.start("id")
                end = match.end("id")
                detected_value = match.group("id")
                if _has_preceding_date_qualifier(text, start) or _has_trailing_date_qualifier(text, end):
                    continue
                output_type = "UNIQUE_ID"
            elif pii_type == "INVOICE_CODE":
                start = match.start()
                end = match.end()
                detected_value = match.group()
                if _has_preceding_date_qualifier(text, start) or _has_trailing_date_qualifier(text, end):
                    continue
                output_type = "UNIQUE_ID"
            else:
                start = match.start()
                end = match.end()
                detected_value = match.group()
                output_type = (
                    "PHONE"
                    if pii_type == "INTERNATIONAL_PHONE"
                    else pii_type
                )

            overlaps = any(
                start < existing_end and end > existing_start
                for existing_start, existing_end in occupied_ranges
            )

            if overlaps:
                continue

            detections.append({
                "type": output_type,
                "value": detected_value,
                "start": start,
                "end": end
            })

            occupied_ranges.append((start, end))

    return detections
