
"""Narrow post-filter for spaCy street_address spans that are really measurements.

The guard rejects a street_address span only when:
1. It starts with a number and a measurement unit.
2. No recognised address cue appears after that measurement.

It never creates detections or changes other PII labels.

Known limitation:
An address such as "1 Mile End" without another address cue
may be rejected. This must be measured during evaluation.
"""

import re


GUARDED_LABELS = {"street_address"}


_UNITS = [
    # Temperature
    "degrees?", "deg", "celsius", "centigrade", "fahrenheit", "kelvin",

    # Length, area, volume and mass
    "km", "kms", "kilomet(?:re|er)s?", "met(?:re|er)s?",
    "cm", "mm", "ft", "feet", "foot", "inch", "inches",
    "miles?", "yards?", "acres?", "kg", "kgs", "kilograms?",
    "grams?", "mg", "lbs?", "pounds?", "oz", "ounces?",
    "lit(?:re|er)s?", "ml", "gallons?",

    # Speed, frequency, power and data
    "mph", "kph", "kmph", "km/h", "m/s", "hz", "khz",
    "mhz", "ghz", "watts?", "kw", "kwh", "volts?",
    "amps?", "psi", "kb", "mb", "gb", "tb", "kcal",
    "calories",

    # Time
    "hours?", "hrs?", "minutes?", "mins?", "seconds?",
    "secs?", "days?", "weeks?", "months?", "years?", "yrs?",

    # Percentage and money
    "percent", "pct", "dollars?", "usd", "euros?", "eur",
    "rupees?", "inr", "rs", "gbp",
]


_LEADING_MEASURE = re.compile(
    r"""^\W*(?:
            [$€£₹]\s*\d[\d,.]*
          | \d[\d,.]*\s*(?:°\s*[CFKcfk]?|%)
          | \d[\d,.]*\s*(?:@@UNITS@@)(?=[^\w]|$)
        )""".replace("@@UNITS@@", "|".join(_UNITS)),
    re.IGNORECASE | re.VERBOSE
)


_CUES = {
    "street", "st", "road", "rd", "avenue", "ave", "av",
    "lane", "ln", "drive", "dr", "way", "boulevard", "blvd",
    "court", "ct", "close", "crescent", "place", "pl",
    "square", "sq", "terrace", "row", "mews", "gardens",
    "park", "highway", "hwy", "marg", "nagar", "sector",
    "colony", "chowk", "cross", "main", "layout", "phase",
    "block", "flat", "floor", "apartment", "apartments",
    "apt", "villa", "house", "plot", "ward", "wing",
    "tower", "towers", "society", "residency", "enclave",
    "extension", "vihar", "puram", "gali", "path",
    "bazaar", "market", "near", "opp", "opposite",
    "behind", "po", "pin", "pincode", "zip",
}


_POSTCODE = re.compile(
    r"\b(?:\d{6}|\d{5}(?:-\d{4})?|"
    r"[A-Za-z]{1,2}\d[A-Za-z\d]?\s*\d[A-Za-z]{2})\b"
)


def has_address_cue(text):
    """Return True when text contains a recognised address cue."""

    if _POSTCODE.search(text):
        return True

    words = re.findall(r"[a-z]+", text.lower())

    return any(word in _CUES for word in words)


def is_measurement_false_positive(span_text):
    """
    Return True when a span looks like a measurement rather than an address.
    """

    match = _LEADING_MEASURE.match(span_text)

    if not match:
        return False

    remaining_text = span_text[match.end():]

    return not has_address_cue(remaining_text)


def apply_guard(text, spans):
    """
    Filter spaCy detections.

    Each span must contain:
        start
        end (exclusive)
        type or label

    Returns:
        kept: spans retained by the guard
        rejected: spans rejected by the guard

    Only street_address spans can be rejected.
    """

    kept = []
    rejected = []

    for span in spans:
        label = span.get("type", span.get("label", ""))

        start = span["start"]
        end = span["end"]

        if (
            not isinstance(start, int)
            or not isinstance(end, int)
            or start < 0
            or end <= start
            or end > len(text)
        ):
            raise ValueError("Invalid span offsets supplied to address guard")

        span_text = text[start:end]

        if (
            label in GUARDED_LABELS
            and is_measurement_false_positive(span_text)
        ):
            rejected.append(span)
        else:
            kept.append(span)

    return kept, rejected
