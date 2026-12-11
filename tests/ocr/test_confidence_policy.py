import pytest

from ml.pii_detector.ocr.confidence_policy import (UNREADABLE_LABEL, ConfidencePolicy, looks_sensitive,
                                   unreadable_mask_items)


def seg(i, text="Hello", conf=0.9, w=100, h=20):
    x = i * 10
    return {"index": i, "text": text, "confidence": conf,
            "bounding_box": [[x, 0], [x + w, 0], [x + w, h], [x, h]]}


def page(n=10, low=(), **kw):
    segs = [seg(i, conf=0.3 if i in low else 0.9, **kw) for i in range(n)]
    return segs, sum(s["confidence"] for s in segs) / n


def test_all_confident_masks_nothing():
    segs, mean = page()
    d = ConfidencePolicy().evaluate(segs, mean)
    assert d.low_indices == []


def test_single_decorative_low_segment_is_masked_not_blocked():
    segs, mean = page(low={4})
    d = ConfidencePolicy().evaluate(segs, mean)
    assert d.low_indices == [4]


def test_count_limit_blocks():
    segs, mean = page(low={0, 1, 2, 3})              # 40% > 30%
    with pytest.raises(ValueError, match="low confidence"):
        ConfidencePolicy(minimum_mean=0.0).evaluate(segs, mean)


def test_count_exactly_at_limit_is_allowed():
    segs, mean = page(low={0, 1, 2})                 # 30% == limit
    assert ConfidencePolicy().evaluate(segs, mean).low_indices == [0, 1, 2]


def test_area_limit_blocks_even_when_count_is_small():
    segs, mean = page()
    segs[0] = seg(0, conf=0.3, w=2000, h=400)        # one huge uncertain block
    mean = sum(s["confidence"] for s in segs) / len(segs)
    with pytest.raises(ValueError, match="text area"):
        ConfidencePolicy().evaluate(segs, mean)


@pytest.mark.parametrize("text", ["john@mail.com", "98765 4", "1234"])
def test_risky_low_segment_blocks_by_default(text):
    segs, mean = page(low={2})
    segs[2]["text"] = text
    with pytest.raises(ValueError, match="digits or '@'"):
        ConfidencePolicy().evaluate(segs, mean)


def test_risky_rule_can_be_switched_off():
    segs, mean = page(low={2})
    segs[2]["text"] = "john@mail.com"
    d = ConfidencePolicy(block_on_risky_low_conf=False).evaluate(segs, mean)
    assert d.low_indices == [2] and d.risky_indices == [2]


def test_mean_gate_still_applies():
    segs, _ = page()
    with pytest.raises(ValueError, match="Initial OCR confidence too low"):
        ConfidencePolicy().evaluate(segs, 0.2)


def test_legacy_mode_blocks_on_any_low_segment():
    segs, mean = page(low={4})
    with pytest.raises(ValueError, match="low confidence"):
        ConfidencePolicy(mode="block").evaluate(segs, mean)


def test_nothing_readable_blocks():
    segs, mean = page(n=3, low={0, 1, 2})
    with pytest.raises(ValueError):
        ConfidencePolicy(minimum_mean=0.0, max_low_count_fraction=1.0,
                         max_low_area_fraction=1.0).evaluate(segs, mean)


def test_empty_segments_block():
    with pytest.raises(ValueError, match="no usable text"):
        ConfidencePolicy().evaluate([], 1.0)


@pytest.mark.parametrize("kw", [{"minimum_segment": 1.5}, {"max_low_count_fraction": -0.1}, {"mode": "x"}])
def test_bad_parameters_rejected(kw):
    with pytest.raises(ValueError):
        ConfidencePolicy(**kw)


def test_mask_items_skip_segments_already_masked_for_pii():
    segs, _ = page(low={1, 2})
    items = unreadable_mask_items([1, 2], segs, already_masked_indices={2})
    assert [i["segment_index"] for i in items] == [1]
    assert items[0]["label"] == UNREADABLE_LABEL


def test_looks_sensitive():
    assert looks_sensitive("a@b") and looks_sensitive("12 34") and not looks_sensitive("Add to cart 12")


@pytest.mark.parametrize("label, expected", [
    ("phone", "[REDACTED:phone_number]"), ("PHONE", "[REDACTED:phone_number]"),
    ("phone_number", "[REDACTED:phone_number]"), ("email", "[REDACTED:email]"),
    ("card", "[REDACTED:credit_debit_card]"), ("street_address", "[REDACTED:street_address]"),
])
def test_placeholders_use_the_backends_canonical_labels(label, expected):
    from ml.pii_detector.ocr.confidence_policy import placeholder_for
    assert placeholder_for(label) == expected
