"""Context-aware post-filtering and label refinement for spaCy NER spans.

This module reduces false-positive HTTP 422 blocks and spurious numeric
redactions on ordinary shopping, UI, and programming webpages while preserving
all genuine PII protection and conservative WARN blocking.

Design principles:
- Only inspects spans with source == "spacy" (regex detections are untouched).
- Never suppresses genuine names, emails, phones, addresses, DOBs, IDs, or
  sensitive URLs/companies.
- Escalates known location/city misclassifications (e.g., "ship to Bengaluru")
  from first_name/last_name (REDACT) to city (WARN) so WARN gates cannot be
  bypassed.
"""

import re
from urllib.parse import urlparse


# Valid 2-letter postal/state abbreviations (US, Canada, Australia, India).
_VALID_STATE_CODES = {
    # US
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID",
    "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS",
    "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK",
    "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV",
    "WI", "WY", "DC", "PR",
    # Canada
    "ON", "QC", "BC", "AB", "MB", "SK", "NS", "NB", "NL", "PE", "YT", "NT", "NU",
    # Australia
    "NSW", "VIC", "QLD", "SA", "TAS", "ACT",
    # India
    "AP", "AR", "AS", "BR", "CG", "DL", "GJ", "HP", "HR", "JH", "JK", "KA",
    "KL", "MH", "ML", "MN", "MP", "MZ", "OD", "PB", "RJ", "TG", "TR", "TS",
    "UK", "UP", "WB",
}

_MAJOR_CITIES = {
    "bengaluru", "bangalore", "mumbai", "delhi", "new delhi", "chennai",
    "hyderabad", "kolkata", "pune", "ahmedabad", "jaipur", "surat", "kochi",
    "noida", "gurgaon", "gurugram", "chandigarh", "indore", "lucknow",
    "london", "new york", "san francisco", "los angeles", "chicago",
    "seattle", "austin", "boston", "toronto", "vancouver", "paris", "berlin",
    "tokyo", "singapore", "dubai", "sydney", "melbourne", "springfield",
}

_SHIP_OR_LOCATION_PREFIX = re.compile(
    r"(?:\b(?:ship(?:ping)?\s+to|deliver(?:y|ing)?\s+to|travel(?:ing)?\s+to|"
    r"fly(?:ing)?\s+to|go(?:ing)?\s+to|mov(?:e|ing)\s+to|liv(?:e|ing)\s+in|"
    r"located\s+in|based\s+in|city\s*:|destination\s*:|origin\s*:)\s*)$",
    re.IGNORECASE,
)

_SPATIAL_PREPOSITION_PREFIX = re.compile(
    r"\b(?:to|in|from|at|near)\s+$",
    re.IGNORECASE,
)

_PERSON_FIELD_CUES = re.compile(
    r"\b(?:first\s*name|last\s*name|full\s*name|customer|recipient|buyer|"
    r"holder|employee|patient|doctor|mr\.?|mrs\.?|ms\.?|dr\.?)\b",
    re.IGNORECASE,
)

_COMPANY_KEEP_SUFFIXES = re.compile(
    r"\b(?:inc|ltd|limited|llc|llp|corp|corporation|co|pvt|gmbh|plc|bank|"
    r"group|partners|associates|holdings|technologies|systems|solutions|"
    r"industries|enterprises|services|consulting|studios|labs)\b",
    re.IGNORECASE,
)

_TRAILING_CORP_SUFFIX_EXTENSION = re.compile(
    r"^(?:[ \t]+(?:pvt\.?\s*ltd\.?|pvt\.?\s*limited|private\s+limited|"
    r"co\.?\s*,?\s*ltd\.?|inc\.?|ltd\.?|limited|llc|llp|corp\.?|corporation|"
    r"gmbh|plc))+",
    re.IGNORECASE,
)

_COMPANY_FIELD_CUES = re.compile(
    r"\b(?:company|employer|organization|organisation|vendor|seller|sold\s+by|"
    r"manufacturer|work(?:s|ing)?\s+at|employed\s+by|client|merchant|business)\b",
    re.IGNORECASE,
)

_EXPLICIT_PERSON_PREFIX = re.compile(
    r"(?:^|[\s|;,-])"
    r"(?<!\bcompany\s)(?<!\bbusiness\s)(?<!\borganization\s)(?<!\borganisation\s)"
    r"(?<!\bmerchant\s)(?<!\bvendor\s)(?<!\bseller\s)(?<!\bemployer\s)"
    r"(?<!\bproduct\s)(?<!\bitem\s)(?<!\bfile\s)(?<!\buser\s)"
    r"(?:(?:full\s*name|first\s*name|last\s*name|customer\s*name|holder\s*name|"
    r"account\s*holder(?:\s*name)?|card\s*holder(?:\s*name)?|cardholder(?:\s*name)?|"
    r"recipient(?:\s*name)?|patient\s*name|applicant\s*name|employee\s*name|"
    r"passenger\s*name)(?:\s*[:#=-]\s*|\s+)"
    r"|name\s*[:#=-]\s*)$",
    re.IGNORECASE,
)

_HONORIFIC_PREFIX = re.compile(r"\b(?:mr|mrs|ms|dr)\.?\s+$", re.IGNORECASE)

_EXPLICIT_PERSON_HEADER_LINE = re.compile(
    r"^\s*(?:full\s*name|customer\s*name|holder\s*name|account\s*holder|"
    r"card\s*holder(?:\s*name)?|cardholder(?:\s*name)?|patient\s*name|"
    r"applicant\s*name|recipient\s*name|employee\s*name)\s*[:=-]?\s*$",
    re.IGNORECASE,
)

_INVOICE_ID_PREFIX = re.compile(
    r"(?:\b(?:invoice|inv\.?|bill|receipt|order|purchase\s*order)\s*"
    r"(?:number|no\.?|id|code|#)|"
    r"(?:invoice|bill|receipt)\s*#)\s*[:#=-]?\s*$",
    re.IGNORECASE,
)

_INVOICE_ID_HEADER_LINE = re.compile(
    r"^\s*(?:invoice|inv\.?|bill|receipt|order)\s*(?:number|no\.?|id|#)\s*[:=-]?\s*$",
    re.IGNORECASE,
)

_INVOICE_SPAN_CODE = re.compile(
    r"^(?:INV|REC|BILL|ORD)[-/]?\d+(?:[-/]\d+)*$",
    re.IGNORECASE,
)

_BARE_REFERENCE_PREFIX = re.compile(
    r"(?:^|[\s|;,-])"
    r"(?:invoice|inv\.?|bill|receipt|order|ref(?:erence)?|ticket)\s*[:#=-]?\s*$",
    re.IGNORECASE,
)

_FIVE_PLUS_DIGITS = re.compile(r"^\d{5,}$")

_STRICT_DATE_CUE_NEARBY = re.compile(
    r"\b(?:date|dated|due|dob|birth|born|expir(?:y|es|ation)|valid\s+thru|"
    r"scheduled|arrives?|delivery)\b",
    re.IGNORECASE,
)

_UI_AND_CATEGORY_WORDS = {
    "apps", "games", "computers", "accessories", "garden", "outdoors",
    "grocery", "gourmet", "foods", "food", "streetwear", "casual", "comfort",
    "fashion", "electronics", "appliances", "furniture", "beauty", "health",
    "books", "toys", "sports", "kitchen", "home", "clothing", "shoes",
    "watches", "bags", "luggage", "automotive", "music", "movies", "software",
    "office", "pet", "supplies", "baby", "tools", "hardware", "type", "see",
    "output", "drag", "drop", "click", "hover", "copy", "paste", "save",
    "reset", "search", "filter", "sort", "clear", "input", "inputs",
    "forms", "buttons", "tables", "alerts", "shopping", "practice", "lab",
}

_PERSONAL_DATE_CUES = re.compile(
    r"\b(?:dob|birth|born|anniversary|issued|issue\s+date|expir(?:y|es|ation)|"
    r"valid\s+thru|hire|hired|joined|graduated|passport|license|aadhaar|"
    r"aadhar|patient|admission|discharge|appointment|scheduled|meeting)\b",
    re.IGNORECASE,
)

_DELIVERY_DATE_CUES = re.compile(
    r"\b(?:delivery|deliver(?:ed|s)?|arrives?|arriving|arrival|get\s+it\s+by|"
    r"ships?|shipping|dispatch(?:ed)?|order\s+within|in\s+stock|fastest|"
    r"estimated|expected\s+by|eta)\b",
    re.IGNORECASE,
)

_YEAR_PATTERN = re.compile(r"\b(?:19|20)\d{2}\b")

_SENSITIVE_URL_KEYS = {
    "token", "access_token", "id_token", "refresh_token", "auth", "code",
    "session", "session_id", "sid", "jsessionid", "key", "api_key", "apikey",
    "secret", "password", "passwd", "pwd", "sig", "signature", "jwt",
    "bearer", "oauth", "email", "phone", "user", "username", "account",
    "otp", "pin", "callback", "redirect", "reset", "verify", "invite",
}

_SENSITIVE_URL_PATHS = (
    "/login", "/signin", "/auth", "/oauth", "/callback", "/reset",
    "/verify", "/account", "/profile", "/checkout", "/payment", "/admin",
    "/dashboard", "/user/",
)

_SENSITIVE_URL_PATH_SEGMENT = re.compile(
    r"/(?:login|signin|auth|oauth|callback|reset|verify|account|"
    r"profile|checkout|payment|admin|dashboard)(?:/|$)|/user/",
    re.IGNORECASE,
)

_PASCALCASE_API_COMPANY_CUES = re.compile(
    r"(?:\b(?:api|sdk|curl|tokens?|card\s+numbers?|webhook|endpoint|status|"
    r"payment\s+methods?|confirmation)\b"
    r"|\b(?:pm|sk_test|pk_test|pi)_[a-z0-9_]+\b"
    r"|[a-z]+_[a-z_]+)",
    re.IGNORECASE,
)

_API_NOUN_SUFFIXES = (
    "Method", "Methods", "Intent", "Intents", "Sheet", "Sheets",
    "Element", "Elements", "Token", "Tokens", "Client", "Session",
    "Hook", "Event", "Param", "Params", "Config", "Request",
    "Response", "Status", "Result", "Schema", "Interface",
    "Component", "Widget", "Handler",
)

_COUNTRY_NAMES_BEFORE_ISO = re.compile(
    r"\b(?:argentina|australia|austria|belgium|brazil|bulgaria|canada|"
    r"colombia|costa\s+rica|croatia|cyprus|czechia|czech\s+republic|"
    r"denmark|estonia|finland|france|germany|gibraltar|greece|"
    r"hong\s+kong|hungary|india|indonesia|ireland|italy|japan|latvia|"
    r"lithuania|luxembourg|malaysia|malta|mexico|netherlands|"
    r"new\s+zealand|norway|panama|poland|portugal|romania|singapore|"
    r"slovakia|slovenia|spain|sweden|switzerland|thailand|"
    r"united\s+arab\s+emirates|united\s+kingdom|united\s+states)\s*\(\s*$",
    re.IGNORECASE,
)

_LANGUAGE_CUES = re.compile(
    r"\b(?:language|lang|locale|english|french|german|spanish|hindi|"
    r"translate|translation|subtitle|subtitles)\b",
    re.IGNORECASE,
)

_RATING_OR_UI_CUES = re.compile(
    r"\b(?:rating|rated|pg-?13|parental|movie|certificate|grade)\b",
    re.IGNORECASE,
)

_ADDRESS_OR_STATE_CUES = re.compile(
    r"\b(?:state|address|street|road|city|zip|postal|pincode|country|province)\b",
    re.IGNORECASE,
)

_IDENTIFIER_NUMBER_CUES = re.compile(
    r"\b(?:pin|otp|cvv|cvc|csc|account|acct|routing|aadhaar|aadhar|ssn|tax|"
    r"id|customer|employee|member|license|passport|card|secret|code|token|"
    r"passcode|mpin|upi)\b",
    re.IGNORECASE,
)

_STOREFRONT_NUMBER_CUES = re.compile(
    r"(?:\b(?:price|total|subtotal|mrp|amount|cost|rs|inr|usd|eur|gbp|"
    r"qty|quantity|count|items?|stars?|rating|reviews?|off|discount|stock|"
    r"gst|cgst|sgst|igst|utgst|vat|cess|fee|charge|charges|shipping|"
    r"delivery|balance|paid|percent|pct|"
    r"units?|pages?|step|delay|ms|seconds?|min|max)\b|[$₹€£%])",
    re.IGNORECASE,
)

_LOCATION_POSTCODE_SUFFIX = re.compile(
    r"^(?P<loc>[A-Za-z][A-Za-z\s.'-]{1,40}?)(?:[,\s\-\u2013\u2014]+)(?P<pin>\d{5,6})$"
)

_PRODUCT_CONTEXT_CUES = re.compile(
    r"\b(?:delivery|arrives?|get\s+it\s+by|price|cart|stars?|rating|"
    r"reviews?|add\s+to\s+cart|in\s+stock|category|item|product|men|women|kids)\b",
    re.IGNORECASE,
)

_PERSONAL_AGE_CUES = re.compile(
    r"\b(?:age|aged|years\s+old|y/o|patient|applicant|student|child|minor|"
    r"adult|dob|born|customer|candidate|employee)\b",
    re.IGNORECASE,
)

_NON_PERSONAL_AGE_CUES = re.compile(
    r"\b(?:warranty|guarantee|emi|months?|days?|hours?|hrs|minutes?|mins|"
    r"return|replacement|shipping|delivery|trial|subscription|plan|stars?|"
    r"ratings?|reviews?|gb|tb|mb|pack|pieces|count|toy|battery|batteries|"
    r"cvc|cvv|digits?|two-digit|three-digit|four-digit|numeric)\b",
    re.IGNORECASE,
)

_DOB_LABEL_PREFIX = re.compile(
    r"\b(?:date\s+of\s+birth|birth\s*date|dob)\s*[:#=-]?\s*$",
    re.IGNORECASE,
)

_DOB_HEADER_LINE = re.compile(
    r"^\s*(?:date\s+of\s+birth|birth\s*date|dob)\s*[:=-]?\s*$",
    re.IGNORECASE,
)

_CVV_OR_CARD_CONTEXT = re.compile(
    r"\b(?:cvv2?|cvc2?|csc|security\s+code|card\s+verification(?:\s+(?:value|code))?|"
    r"card\s*(?:no\.?|number)|credit\s*card|debit\s*card|payment\s*card|"
    r"expir(?:y|ation)|valid\s+thru)\b",
    re.IGNORECASE,
)

_NON_CVV_NUMERIC_PREFIX = re.compile(
    r"\b(?:item\s*code|order\s*total|order\s*(?:id|no\.?|number)?|total|subtotal|"
    r"amount|price|mrp|gst|cgst|sgst|igst|tax|qty|quantity|room|port|step|"
    r"batch|error(?:\s*code)?|status(?:\s*code)?|pin|zip|otp|age|year)\b"
    r"[^.\n]{0,20}$",
    re.IGNORECASE,
)


def _line_bounds(text: str, start: int, end: int) -> tuple[int, int, str]:
    line_start = text.rfind("\n", 0, start)
    line_start = 0 if line_start == -1 else line_start + 1
    line_end = text.find("\n", end)
    line_end = len(text) if line_end == -1 else line_end
    return line_start, line_end, text[line_start:line_end]


def _is_non_sensitive_category_company(text: str, start: int, end: int) -> bool:
    span_text = text[start:end].strip()
    _, _, line_text = _line_bounds(text, start, end)

    if _COMPANY_KEEP_SUFFIXES.search(span_text) or _COMPANY_FIELD_CUES.search(line_text):
        return False

    if span_text.startswith("&"):
        return True

    if "&" in span_text or " and " in span_text.lower():
        words = re.findall(r"[a-z]+", line_text.lower())
        if any(w in _UI_AND_CATEGORY_WORDS for w in words):
            return True

    # CamelCase / PascalCase API or UI identifiers (e.g. PaymentMethods, PaymentIntent, PaymentSheet)
    if re.fullmatch(r"[A-Z][a-z]+(?:[A-Z][a-z0-9]+)+", span_text) and span_text.endswith(_API_NOUN_SUFFIXES):
        window = text[max(0, start - 120):min(len(text), end + 120)]
        if _PASCALCASE_API_COMPANY_CUES.search(window):
            return True

    return False


_COPYRIGHT_DATE_CUES = re.compile(
    r"(?:©|\bcopyright\b|\ball\s+rights\s+reserved\b)",
    re.IGNORECASE,
)


def _is_copyright_year_range(text: str, start: int, end: int) -> bool:
    span_text = text[start:end].strip()
    if not re.fullmatch(r"(?:19|20)\d{2}\s*[–—-]\s*(?:19|20)\d{2}", span_text):
        return False
    _, _, line_text = _line_bounds(text, start, end)
    if _PERSONAL_DATE_CUES.search(line_text):
        return False
    return bool(_COPYRIGHT_DATE_CUES.search(line_text))


def _is_delivery_date_false_positive(text: str, start: int, end: int) -> bool:
    span_text = text[start:end].strip()
    if _YEAR_PATTERN.search(span_text):
        return False

    _, _, line_text = _line_bounds(text, start, end)
    window = text[max(0, start - 60):min(len(text), end + 40)]

    if _PERSONAL_DATE_CUES.search(line_text) or _PERSONAL_DATE_CUES.search(window):
        return False

    return bool(_DELIVERY_DATE_CUES.search(line_text) or _DELIVERY_DATE_CUES.search(window))


def _is_non_sensitive_url_or_code(text: str, start: int, end: int) -> bool:
    span_text = text[start:end].strip()
    lower_span = span_text.lower()

    # Code expressions such as "hiddenText.hidden = !hiddenText.hidden"
    if not lower_span.startswith(("http://", "https://", "ftp://", "mailto:")):
        if any(tok in span_text for tok in ("=", "!", "(", ")", "{", "}", ";", " ")):
            return True
        if re.fullmatch(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", span_text):
            return True

    candidate = span_text if "://" in span_text else f"https://{span_text}"
    try:
        parsed = urlparse(candidate)
    except ValueError:
        return False

    host = (parsed.hostname or "").lower()
    if not host or "." not in host:
        # Localhost or unparseable host stays conservative (WARN)
        if host in {"localhost", "127.0.0.1"}:
            return False
        return "=" in span_text or " " in span_text

    if parsed.username or parsed.password:
        return False

    if host in {"localhost", "127.0.0.1"} or host.startswith(("192.168.", "10.", "172.")):
        return False
    if host.endswith((".local", ".internal")):
        return False

    if parsed.query or parsed.fragment:
        query_lower = (parsed.query + "&" + parsed.fragment).lower()
        if any(k in query_lower for k in _SENSITIVE_URL_KEYS):
            return False
        return False

    path_lower = (parsed.path or "").lower()
    if _SENSITIVE_URL_PATH_SEGMENT.search(path_lower):
        return False

    # Clean public URL without credentials, query params, or auth/account paths
    return lower_span.startswith(("http://", "https://", "www."))


def _is_non_state_code(text: str, start: int, end: int) -> bool:
    span_text = text[start:end].strip()
    if len(span_text) != 2 or not span_text.isalpha():
        return False

    line_start, _, line_text = _line_bounds(text, start, end)
    rel_start = start - line_start
    rel_end = end - line_start
    local_window = line_text[max(0, rel_start - 35):min(len(line_text), rel_end + 35)]
    if re.search(r"\b(?:state|address|zip|postal|pincode)\s*:", line_text, re.IGNORECASE):
        return False

    upper = span_text.upper()
    if _LANGUAGE_CUES.search(line_text):
        return True

    # ISO country code in parentheses immediately following a country name (e.g. 'Canada (CA)', 'Panama (PA)')
    prefix = text[max(0, start - 35):start]
    suffix = text[end:min(len(text), end + 4)]
    if suffix.startswith(")") and _COUNTRY_NAMES_BEFORE_ISO.search(prefix):
        return True

    # 'OK' as a standalone status word (e.g. '3DS Frictionless flow OK') without city/address cues
    if upper == "OK" and not _ADDRESS_OR_STATE_CUES.search(local_window):
        if not re.search(r",\s*$", prefix):
            return True

    if _ADDRESS_OR_STATE_CUES.search(local_window):
        return False

    if upper not in _VALID_STATE_CODES:
        if _RATING_OR_UI_CUES.search(line_text):
            return True
        if upper in {"EN", "PG", "UI", "QA", "JS", "TS"}:
            return True

    return False


def _is_generic_storefront_number(text: str, start: int, end: int) -> bool:
    span_text = text[start:end].strip()
    digits_only = re.sub(r"[,\s.]", "", span_text)
    if not digits_only.isdigit() or len(digits_only) > 6:
        return False

    _, _, line_text = _line_bounds(text, start, end)
    if _IDENTIFIER_NUMBER_CUES.search(line_text):
        return False

    return bool(_STOREFRONT_NUMBER_CUES.search(line_text))


def _is_non_cvv_three_digit_false_positive(text: str, start: int, end: int) -> bool:
    """Filter arbitrary 3-digit spaCy `cvv` guesses when no CVV or card context exists."""
    if _is_generic_storefront_number(text, start, end):
        return True

    line_start, line_end, line_text = _line_bounds(text, start, end)
    prefix = text[line_start:start]
    if _NON_CVV_NUMERIC_PREFIX.search(prefix) and not re.search(
        r"\b(?:cvv2?|cvc2?|csc|security\s+code|card\s+verification)\b",
        prefix[-40:],
        re.IGNORECASE,
    ):
        return True

    if _CVV_OR_CARD_CONTEXT.search(line_text):
        return False

    if not prefix.strip() and line_start > 0:
        prev_line = _previous_nonempty_line(text, line_start)
        if _CVV_OR_CARD_CONTEXT.search(prev_line):
            return False

    window = text[max(0, start - 120):min(len(text), end + 120)]
    if _CVV_OR_CARD_CONTEXT.search(window):
        return False

    return True


def _should_refine_date_to_dob(text: str, start: int, end: int) -> bool:
    """Refine spaCy `date` to `date_of_birth` only when explicitly labelled as DOB."""
    line_start, _, _ = _line_bounds(text, start, end)
    prefix = text[line_start:start]
    same_clause = re.split(r"[|;\t,]| {3,}", prefix)[-1][-50:]
    if _DOB_LABEL_PREFIX.search(same_clause):
        return True
    if not prefix.strip() and line_start > 0:
        prev_line = _previous_nonempty_line(text, line_start)
        if _DOB_HEADER_LINE.match(prev_line):
            return True
    return False


def _is_product_name_false_positive(text: str, start: int, end: int) -> bool:
    span_text = text[start:end].strip()
    _, _, line_text = _line_bounds(text, start, end)
    if _PERSON_FIELD_CUES.search(line_text):
        return False

    lower_span = span_text.lower()
    window = text[max(0, start - 60):min(len(text), end + 60)]
    if lower_span in {"mastercard", "visa", "rupay", "amex", "paypal"} and re.search(
        r"\b(?:payment|card|pay\s+with|method|checkout)\b|\b\d{4}[-\s]\d{4}[-\s]\d{4}[-\s]\d{4}\b",
        line_text + "\n" + window,
        re.IGNORECASE,
    ):
        return True
    if _PRODUCT_CONTEXT_CUES.search(line_text) or _PRODUCT_CONTEXT_CUES.search(window):
        if re.search(r"\d", span_text) or any(
            w in lower_span.split() for w in ("men", "women", "kids", "xl", "xxl", "pack", "gb", "tb")
        ):
            return True

    return False


_DOCUMENT_HEADING_NAME_TOKENS = frozenset({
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

_DOCUMENT_HEADING_LINE_CUES = re.compile(
    r"\b(?:document|invoice|receipt|slip|certificate|summary|report|"
    r"statement|playground|template|confirmation|placeholder|placeholders|"
    r"sample|identity\s+card|tax\s+invoice|payment\s+slip)\b",
    re.IGNORECASE,
)


def _is_structural_heading_name_false_positive(text: str, start: int, end: int) -> bool:
    """Filter spaCy person-name false positives on structural document title tokens."""
    span_text = text[start:end].strip()
    if not span_text:
        return False

    _, _, line_text = _line_bounds(text, start, end)
    if _PERSON_FIELD_CUES.search(line_text) or re.search(r"\bname\s*[:#=-]", line_text, re.IGNORECASE):
        return False

    tokens = re.findall(r"[A-Za-z]+", span_text.lower())
    if not tokens or not all(tok in _DOCUMENT_HEADING_NAME_TOKENS for tok in tokens):
        return False

    return bool(_DOCUMENT_HEADING_LINE_CUES.search(line_text))


def _should_escalate_to_city(text: str, start: int, end: int) -> bool:
    span_text = text[start:end].strip()
    _, _, line_text = _line_bounds(text, start, end)
    if _PERSON_FIELD_CUES.search(line_text):
        return False

    prefix = text[max(0, start - 40):start]
    if _SHIP_OR_LOCATION_PREFIX.search(prefix):
        return True

    if span_text.lower() in _MAJOR_CITIES and _SPATIAL_PREPOSITION_PREFIX.search(prefix):
        return True

    return False


def _is_non_personal_age(text: str, start: int, end: int) -> bool:
    _, _, line_text = _line_bounds(text, start, end)
    window = text[max(0, start - 40):min(len(text), end + 40)]

    if _PERSONAL_AGE_CUES.search(line_text):
        return False

    return bool(_NON_PERSONAL_AGE_CUES.search(line_text) or _NON_PERSONAL_AGE_CUES.search(window))


def _previous_nonempty_line(text: str, line_start: int) -> str:
    pos = line_start - 1
    while pos > 0:
        prev_start = text.rfind("\n", 0, pos)
        prev_start = 0 if prev_start == -1 else prev_start + 1
        candidate = text[prev_start:pos].strip()
        if candidate:
            return candidate
        pos = prev_start - 1
    return ""


def _should_refine_company_to_full_name(text: str, start: int, end: int) -> bool:
    """Refine a spacy `company_name` span to `full_name` ONLY with explicit person context."""
    span_text = text[start:end].strip()
    if not span_text or "&" in span_text or re.search(r"\d", span_text):
        return False
    if _COMPANY_KEEP_SUFFIXES.search(span_text):
        return False

    words = re.findall(r"[A-Za-z][A-Za-z'.-]*", span_text)
    if len(words) < 2 or len(words) > 4:
        return False
    if any(w.lower() in _UI_AND_CATEGORY_WORDS for w in words):
        return False

    line_start, _, line_text = _line_bounds(text, start, end)
    if _COMPANY_FIELD_CUES.search(line_text):
        return False

    prefix = text[line_start:start]
    if _EXPLICIT_PERSON_PREFIX.search(prefix) or _HONORIFIC_PREFIX.search(prefix):
        return True

    if not prefix.strip() and line_start > 0:
        prev_line = _previous_nonempty_line(text, line_start)
        if _EXPLICIT_PERSON_HEADER_LINE.match(prev_line):
            return True

    return False


def _next_nonempty_line(text: str, line_end: int) -> str:
    pos = line_end + 1
    n = len(text)
    while pos < n:
        nxt_end = text.find("\n", pos)
        nxt_end = n if nxt_end == -1 else nxt_end
        candidate = text[pos:nxt_end].strip()
        if candidate:
            return candidate
        pos = nxt_end + 1
    return ""


_TRAILING_STACKED_DATE_CUE = re.compile(
    r"^\s*\(?(?:due\s*date|issue\s*date|birth\s*date|date\s+of\s+birth|dob|"
    r"expir(?:y|ation)\s*date|delivery\s*date|scheduled\s*date)\b",
    re.IGNORECASE,
)


def _has_trailing_date_cue(text: str, end: int, line_end: int) -> bool:
    """Return True when the text after the span qualifies it as a date."""
    raw_suffix = text[end:line_end]
    same_clause_suffix = re.split(
        r"[|;\t]| {3,}|,\s*(?=[A-Za-z][A-Za-z\s]{1,30}[:=#])",
        raw_suffix,
        maxsplit=1,
    )[0][:40]
    if _STRICT_DATE_CUE_NEARBY.search(same_clause_suffix):
        return True

    if not raw_suffix.strip() and line_end < len(text):
        next_line = _next_nonempty_line(text, line_end)
        if _TRAILING_STACKED_DATE_CUE.match(next_line):
            return True

    return False


def _should_refine_bare_reference_to_unique_id(text: str, start: int, end: int) -> bool:
    """Refine a 5+ digit span (e.g. 'Order 20481', 'Invoice 58291', 'Receipt 729104') to `unique_id`."""
    span_text = text[start:end].strip()
    if not _FIVE_PLUS_DIGITS.fullmatch(span_text):
        return False

    line_start, line_end, _ = _line_bounds(text, start, end)
    prefix = text[line_start:start]
    if _STRICT_DATE_CUE_NEARBY.search(prefix[-50:]):
        return False
    if _has_trailing_date_cue(text, end, line_end):
        return False
    if _ADDRESS_OR_STATE_CUES.search(prefix[-40:]) or re.search(
        r"\b(?:pin|otp|cvv|zip|postal|pincode)\b", prefix[-40:], re.IGNORECASE
    ):
        return False

    return bool(_BARE_REFERENCE_PREFIX.search(prefix))


def _should_refine_invoice_date_to_unique_id(text: str, start: int, end: int) -> bool:
    """Refine a spacy `date` span to `unique_id` ONLY when clearly an invoice/bill ID."""
    span_text = text[start:end].strip()
    if not span_text or not re.search(r"\d", span_text):
        return False

    line_start, line_end, _ = _line_bounds(text, start, end)
    prefix = text[line_start:start]
    if _STRICT_DATE_CUE_NEARBY.search(prefix[-50:]):
        return False

    if _has_trailing_date_cue(text, end, line_end):
        return False

    if _INVOICE_SPAN_CODE.match(span_text):
        return True

    if _INVOICE_ID_PREFIX.search(prefix):
        return True

    if _should_refine_bare_reference_to_unique_id(text, start, end):
        return True

    if not prefix.strip() and line_start > 0:
        prev_line = _previous_nonempty_line(text, line_start)
        if not _STRICT_DATE_CUE_NEARBY.search(prev_line) and _INVOICE_ID_HEADER_LINE.match(prev_line):
            return True

    return False


def apply_context_guard(text: str, detections: list[dict]) -> list[dict]:
    """Refine or filter spaCy detections using surrounding context."""
    refined = []

    for item in detections:
        if item.get("source") != "spacy":
            refined.append(item)
            continue

        start = item["start"]
        end = item["end"]
        label = item["type"].strip().lower()

        if label in {"first_name", "last_name"}:
            if _should_escalate_to_city(text, start, end):
                updated = dict(item)
                updated["type"] = "city"
                refined.append(updated)
                continue
            if _is_product_name_false_positive(text, start, end):
                continue
            if _is_structural_heading_name_false_positive(text, start, end):
                continue
            if label == "last_name":
                line_start, _, _ = _line_bounds(text, start, end)
                prefix = text[line_start:start]
                m_fn = re.search(r"([A-Z][a-z]{1,24})\s+$", prefix)
                if m_fn and _EXPLICIT_PERSON_PREFIX.search(prefix[:m_fn.start(1)]):
                    f_start = line_start + m_fn.start(1)
                    f_end = line_start + m_fn.end(1)
                    if not _COMPANY_KEEP_SUFFIXES.search(text[f_start:end]) and not any(
                        f_start < d["end"] and f_end > d["start"]
                        for d in (refined + detections)
                    ):
                        refined.append({
                            "type": "first_name",
                            "start": f_start,
                            "end": f_end,
                            "source": "spacy",
                        })

        elif label == "company_name":
            if _is_non_sensitive_category_company(text, start, end):
                continue
            if _should_refine_company_to_full_name(text, start, end):
                updated = dict(item)
                updated["type"] = "full_name"
                refined.append(updated)
                continue
            _, line_end, _ = _line_bounds(text, start, end)
            trailing = text[end:line_end]
            m_corp = _TRAILING_CORP_SUFFIX_EXTENSION.match(trailing)
            if m_corp:
                updated = dict(item)
                updated["end"] = end + m_corp.end()
                refined.append(updated)
                continue

        elif label == "date":
            if re.fullmatch(r"\d{9,}", text[start:end].strip()):
                continue
            if _is_copyright_year_range(text, start, end):
                continue
            if _is_delivery_date_false_positive(text, start, end):
                continue
            if _should_refine_date_to_dob(text, start, end):
                updated = dict(item)
                updated["type"] = "date_of_birth"
                refined.append(updated)
                continue
            if _should_refine_invoice_date_to_unique_id(text, start, end):
                updated = dict(item)
                updated["type"] = "unique_id"
                refined.append(updated)
                continue

        elif label == "url":
            if _is_non_sensitive_url_or_code(text, start, end):
                continue

        elif label in {"county", "city", "state"}:
            if label == "state" and _is_non_state_code(text, start, end):
                continue
            raw_span = text[start:end]
            m = _LOCATION_POSTCODE_SUFFIX.match(raw_span.strip())
            if m:
                leading_ws = len(raw_span) - len(raw_span.lstrip())
                loc_text = m.group("loc").strip()
                loc_start = start + leading_ws + m.start("loc")
                loc_end = start + leading_ws + m.end("loc")
                pin_start = start + leading_ws + m.start("pin")
                pin_end = start + leading_ws + m.end("pin")
                loc_label = "city" if loc_text.lower() in _MAJOR_CITIES else label
                loc_item = dict(item)
                loc_item["type"] = loc_label
                loc_item["start"] = loc_start
                loc_item["end"] = loc_end
                refined.append(loc_item)
                refined.append({
                    "type": "postcode",
                    "start": pin_start,
                    "end": pin_end,
                    "source": item.get("source", "spacy"),
                })
                continue

        elif label == "age":
            if _is_non_personal_age(text, start, end):
                continue

        elif label in {"pin", "postcode"}:
            if _should_refine_bare_reference_to_unique_id(text, start, end):
                updated = dict(item)
                updated["type"] = "unique_id"
                refined.append(updated)
                continue
            if label == "pin" and _is_generic_storefront_number(text, start, end):
                continue

        elif label in {"customer_id", "employee_id", "account_number", "unique_id"}:
            if _is_generic_storefront_number(text, start, end):
                continue

        elif label == "cvv":
            if _is_non_cvv_three_digit_false_positive(text, start, end):
                continue

        refined.append(item)

    return refined
