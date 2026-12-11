# Evaluation: pipeline=real, detector=medha, split=all

| Metric | Value |
|---|---|
| screenshots | 15 |
| pages_released | 11 |
| block_rate_pct | 26.7 |
| block_rate_on_clean_pages_pct | 0.0 |
| block_reasons | {'WARN_BLOCK': 4} |
| pii_items | 48 |
| pii_protected_by_redaction_pct | 68.8 |
| pii_protected_only_by_blocking_pct | 31.2 |
| pii_protected_pct | 100.0 |
| pii_text_protected_pct | 100.0 |
| pii_image_protected_pct | 100.0 |
| surviving_in_text | 0 |
| surviving_in_image | 0 |
| masked_uncertain_segments | 4 |
| false_pii_redactions | 1 |
| errors | 0 |

## By PII type
| Type | n | protected % | text % | image % |
|---|---|---|---|---|
| ADDRESS | 8 | 100.0 | 100.0 | 100.0 |
| CARD | 5 | 100.0 | 100.0 | 100.0 |
| EMAIL | 13 | 100.0 | 100.0 | 100.0 |
| NAME | 13 | 100.0 | 100.0 | 100.0 |
| PHONE | 9 | 100.0 | 100.0 | 100.0 |

## Unprotected items (0)

_Note: 'protected' means not recoverable from the outgoing text AND >=90% of the planted box covered in the image, or the page was blocked. A pass here means no planted PII leaked in this set; it is not a proof for unseen screenshots._