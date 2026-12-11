# Evaluation: pipeline=real, detector=regex, split=all

| Metric | Value |
|---|---|
| screenshots | 15 |
| pages_released | 6 |
| block_rate_pct | 60.0 |
| block_rate_on_clean_pages_pct | 0.0 |
| block_reasons | {'LOW_CONF': 9} |
| pii_items | 48 |
| pii_protected_by_redaction_pct | 12.5 |
| pii_protected_only_by_blocking_pct | 66.7 |
| pii_protected_pct | 79.2 |
| pii_text_protected_pct | 79.2 |
| pii_image_protected_pct | 83.3 |
| surviving_in_text | 10 |
| surviving_in_image | 8 |
| masked_uncertain_segments | 4 |
| false_pii_redactions | 0 |
| errors | 0 |

## By PII type
| Type | n | protected % | text % | image % |
|---|---|---|---|---|
| ADDRESS | 8 | 62.5 | 62.5 | 62.5 |
| CARD | 5 | 100.0 | 100.0 | 100.0 |
| EMAIL | 13 | 76.9 | 76.9 | 76.9 |
| NAME | 13 | 69.2 | 69.2 | 84.6 |
| PHONE | 9 | 100.0 | 100.0 | 100.0 |

## Unprotected items (10)
- shot_01_checkout_normal.png [NAME] text-survival=full image-coverage=1.0
- shot_01_checkout_normal.png [EMAIL] text-survival=full image-coverage=0.0
- shot_01_checkout_normal.png [ADDRESS] text-survival=full image-coverage=0.0
- shot_07_checkout_dark.png [NAME] text-survival=full image-coverage=0.0
- shot_07_checkout_dark.png [EMAIL] text-survival=full image-coverage=0.0
- shot_07_checkout_dark.png [ADDRESS] text-survival=full image-coverage=0.0
- shot_10_invoice_lowcontrast.png [NAME] text-survival=full image-coverage=0.0
- shot_10_invoice_lowcontrast.png [ADDRESS] text-survival=partial image-coverage=0.0
- shot_10_invoice_lowcontrast.png [EMAIL] text-survival=full image-coverage=0.0
- shot_11_article_normal.png [NAME] text-survival=full image-coverage=1.0

_Note: 'protected' means not recoverable from the outgoing text AND >=90% of the planted box covered in the image, or the page was blocked. A pass here means no planted PII leaked in this set; it is not a proof for unseen screenshots._