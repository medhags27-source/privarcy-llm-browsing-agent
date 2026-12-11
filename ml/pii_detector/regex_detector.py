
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

_NON_AADHAAR_ID_PREFIX = re.compile(
    r"(?:\b(?:order|invoice|inv\.?|receipt|tracking|shipment|waybill|awb|"
    r"account|acct|routing|aba|iban|card|payment|pm|txn|transaction|utr|ref(?:erence)?)"
    r"(?:\s*(?:number|no\.?|id|code|#))?\s*[:#=-]?\s*|_)$",
    re.IGNORECASE,
)

_CARD_CONTEXT_PREFIX = re.compile(
    r"\b(?:card\s*(?:no\.?|number)|credit\s*card|debit\s*card|payment\s*card|"
    r"visa|mastercard|rupay|amex|american\s+express|discover|jcb|unionpay)\b"
    r"\s*[:#=-]?\s*$",
    re.IGNORECASE,
)

_CARD_CONFUSABLE_TRANS = str.maketrans({
    "l": "1",
    "I": "1",
    "|": "1",
    "O": "0",
    "o": "0",
})


def _passes_luhn(digits: str) -> bool:
    """Return True if a numeric string satisfies the standard Luhn checksum."""
    if not digits.isdigit() or len(digits) < 13 or len(digits) > 19:
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        val = int(ch)
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


def _is_valid_card_candidate(text: str, start: int, candidate: str) -> bool:
    """Validate pure-digit and OCR-confused card candidates without false positives on words."""
    compact = re.sub(r"[-\s]", "", candidate)
    has_confusable = any(ch in "lI|Oo" for ch in compact)
    normalized = compact.translate(_CARD_CONFUSABLE_TRANS)
    if not normalized.isdigit():
        return False

    if not has_confusable:
        # Pure-digit 15/16-digit PANs remain protected; other lengths require Luhn.
        return len(normalized) in {15, 16} or _passes_luhn(normalized)

    # Reject mixed-letter OCR candidates unless real digits dominate, PAN prefix matches, and Luhn passes.
    digit_count = sum(ch.isdigit() for ch in compact)
    has_label = bool(_CARD_CONTEXT_PREFIX.search(text[max(0, start - 40):start]))
    min_digits = 4 if has_label else 6
    if digit_count < min_digits or normalized[0] not in {"3", "4", "5", "6"}:
        return False
    return _passes_luhn(normalized)


PII_PATTERNS = {
    "EMAIL": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",

    # Indian mobile numbers (continuous, 5+5 spaced/hyphenated, or 3-3-4 after +91)
    "PHONE": r"(?<!\d)(?:\+91[-\s]?)?[6-9](?:\d{9}|\d{4}[-\s]\d{5}|\d{2}[-\s]\d{3}[-\s]\d{4})(?!\d)",

    # International numbers with an explicit + country code
    "INTERNATIONAL_PHONE": (
        r"(?<!\w)\+(?:[1-9]\d{0,2})[ -]?"
        r"(?:\(?\d{2,4}\)?[ -]?){1,3}"
        r"\d{3,4}(?!\d)"
    ),

    # Pure-digit PANs + guarded OCR-confused 4-4-4-4 / 4-6-5 PANs validated by Luhn
    "CREDIT_CARD": (
        r"(?<![A-Za-z0-9])(?:\d{4}[-\s]?){3}\d{4}(?![A-Za-z0-9])"
        r"|(?<![A-Za-z0-9])3[47]\d{2}[-\s]?\d{6}[-\s]?\d{5}(?![A-Za-z0-9])"
        r"|(?<![A-Za-z0-9])(?:[0-9lI|Oo]{4}[-\s]){3}[0-9lI|Oo]{4}(?![A-Za-z0-9])"
        r"|(?<![A-Za-z0-9])3[47][0-9lI|Oo]{2}[-\s][0-9lI|Oo]{6}[-\s][0-9lI|Oo]{5}(?![A-Za-z0-9])"
    ),

    "CVV_CONTEXT": (
        r"\b(?:card\s+verification\s+(?:value|code)|card\s+security\s+code|"
        r"security\s+code|cvv2?|cvc2?|csc)\b"
        r"(?:[ \t]*\([^)]*\))?"
        r"[ \t]*[:#=-]?[ \t]*(?:\r?\n[ \t]*)?"
        r"(?P<cvv>(?<!\d)\d{3,4}(?![\d-]))"
    ),

    "CARD_EXPIRY_CONTEXT": (
        r"\b(?:card\s+expir(?:y|ation)(?:\s+date)?|expir(?:y|ation)(?:\s+date)?|"
        r"exp\.?\s*date|valid\s+(?:thru|until)|good\s+thru)\b"
        r"[ \t]*[:#=-]?[ \t]*(?:\r?\n[ \t]*)?"
        r"(?P<expiry>(?<!\d)(?:0[1-9]|1[0-2])\s*/\s*(?:\d{2}|\d{4})(?!\d))"
    ),

    "AADHAAR_CONTEXT": (
        r"\b(?:aadhaar|aadhar)\b"
        r"(?:\s+(?:card|number|no\.?))?"
        r"\s*[:#=-]?\s*"
        r"(?:is\s+)?"
        r"(?P<number>(?<!\d)\d{4}(?:[\s-]?\d{4}){2}(?!\d))"
    ),

    # Unlabelled Aadhaar: spaced/hyphenated 4-4-4 or standard continuous [2-9] 12-digit
    "AADHAAR": (
        r"(?<!\d)\d{4}(?:\s\d{4}\s\d{4}|-\d{4}-\d{4})(?!\d)"
        r"|(?<!\d)[2-9]\d{11}(?!\d)"
    ),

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
    "CREDIT_CARD",
    "AADHAAR_CONTEXT",
    "AADHAAR",
    "PHONE",
    "INTERNATIONAL_PHONE",
    "CVV_CONTEXT",
    "CARD_EXPIRY_CONTEXT",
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

            if pii_type == "CREDIT_CARD":
                start = match.start()
                end = match.end()
                detected_value = match.group()
                if not _is_valid_card_candidate(text, start, detected_value):
                    continue
                output_type = "CREDIT_CARD"
            elif pii_type == "CVV_CONTEXT":
                start = match.start("cvv")
                end = match.end("cvv")
                detected_value = match.group("cvv")
                if re.match(r"^\s*-?\s*digits?\b", text[end:end + 15], re.IGNORECASE):
                    continue
                output_type = "CVV"
            elif pii_type == "CARD_EXPIRY_CONTEXT":
                start = match.start("expiry")
                end = match.end("expiry")
                detected_value = match.group("expiry")
                line_start = text.rfind("\n", 0, start)
                line_start = 0 if line_start == -1 else line_start + 1
                if re.search(r"\b(?:dob|birth)\b", text[line_start:start], re.IGNORECASE):
                    continue
                output_type = "CARD_EXPIRY"
            elif pii_type == "AADHAAR_CONTEXT":
                start = match.start("number")
                end = match.end("number")
                detected_value = match.group("number")
                output_type = "AADHAAR"
            elif pii_type == "AADHAAR":
                start = match.start()
                end = match.end()
                detected_value = match.group()
                prefix = text[max(0, start - 35):start]
                if _NON_AADHAAR_ID_PREFIX.search(prefix):
                    continue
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
