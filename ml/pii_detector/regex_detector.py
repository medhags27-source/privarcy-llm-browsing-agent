
import re


PII_PATTERNS = {
    "EMAIL": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",

    # Indian mobile numbers
    "PHONE": r"(?<!\d)(?:\+91[-\s]?)?[6-9]\d{9}(?!\d)",

    # International numbers with an explicit + country code
    "INTERNATIONAL_PHONE": (
        r"(?<!\w)\+(?:[1-9]\d{0,2})[ -]?"
        r"(?:\(?\d{2,4}\)?[ -]?){1,2}"
        r"\d{3,4}(?!\d)"
    ),

    "CREDIT_CARD": r"\b(?:\d{4}[-\s]?){3}\d{4}\b",

    "AADHAAR_CONTEXT": (
        r"\b(?:aadhaar|aadhar)\b"
        r"(?:\s+(?:card|number|no\.?))?"
        r"\s*[:#-]?\s*"
        r"(?:is\s+)?"
        r"(?P<number>(?<!\d)\d{4}(?:[\s-]?\d{4}){2}(?!\d))"
    ),

    "AADHAAR": r"\b\d{4}\s\d{4}\s\d{4}\b",
}


DETECTION_ORDER = [
    "EMAIL",
    "PHONE",
    "INTERNATIONAL_PHONE",
    "CREDIT_CARD",
    "AADHAAR_CONTEXT",
    "AADHAAR",
]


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
