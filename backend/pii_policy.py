
"""
Conservative PII handling policy.

REDACT: Replace the detected value.
WARN: Requires contextual review; never automatically allow.
IGNORE: No redaction based on this label alone.
Unknown labels default to REDACT.
"""

REDACT = "redact"
WARN = "warn"
IGNORE = "ignore"


PII_POLICY = {
    # Direct personal identifiers
    "first_name": REDACT,
    "last_name": REDACT,
    "user_name": REDACT,
    "email": REDACT,
    "phone_number": REDACT,
    "fax_number": REDACT,
    "street_address": REDACT,
    "postcode": REDACT,
    "coordinate": REDACT,
    "date_of_birth": REDACT,

    # Context-dependent information
    "age": WARN,
    "date": WARN,
    "date_time": WARN,
    "time": WARN,
    "city": WARN,
    "state": WARN,
    "country": WARN,
    "county": WARN,
    "company_name": WARN,
    "occupation": WARN,
    "education_level": WARN,
    "employment_status": WARN,
    "swift_bic": WARN,
    "url": WARN,

    # Sensitive personal attributes
    "gender": REDACT,
    "race_ethnicity": REDACT,
    "religious_belief": REDACT,
    "political_view": REDACT,
    "sexuality": REDACT,

    # Health information
    "blood_type": REDACT,
    "biometric_identifier": REDACT,
    "health_plan_beneficiary_number": REDACT,
    "medical_record_number": REDACT,

    # Financial information
    "account_number": REDACT,
    "bank_routing_number": REDACT,
    "credit_debit_card": REDACT,
    "cvv": REDACT,

    # Authentication secrets
    "pin": REDACT,
    "password": REDACT,
    "api_key": REDACT,
    "http_cookie": REDACT,

    # Government and unique identifiers
    "ssn": REDACT,
    "tax_id": REDACT,
    "unique_id": REDACT,
    "customer_id": REDACT,
    "employee_id": REDACT,
    "certificate_license_number": REDACT,

    # Network and device identifiers
    "ipv4": REDACT,
    "ipv6": REDACT,
    "mac_address": REDACT,
    "device_identifier": REDACT,

    # Vehicle identifiers
    "license_plate": REDACT,
    "vehicle_identifier": REDACT,

    # Usually non-identifying by itself
    "language": IGNORE,
}


def get_pii_action(label: str) -> str:
    """Return the privacy action for a detected PII label."""
    normalized_label = label.strip().lower()
    return PII_POLICY.get(normalized_label, REDACT)


def is_redaction_required(label: str) -> bool:
    """Return True when the detected value must be redacted."""
    return get_pii_action(label) == REDACT


def requires_review(label: str) -> bool:
    """Return True when contextual review is required."""
    return get_pii_action(label) == WARN


def requires_masking(label: str) -> bool:
    """Return True when a detected value must be masked by default (REDACT or WARN)."""
    return get_pii_action(label) in {REDACT, WARN}
