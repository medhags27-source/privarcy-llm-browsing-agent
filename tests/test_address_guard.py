
import pytest

from ml.pii_detector.address_guard import (
    apply_guard,
    is_measurement_false_positive as fp
)


@pytest.mark.parametrize("span", [
    "25 degrees Celsius",
    "100 degrees Celsius at",
    "25 Fahrenheit",
    "25 Kelvin",
    "72°F",
    "25 °C",
    "98.6 degrees",
    "5 kg",
    "60 km/h",
    "40%",
    "10 percent",
    "$25",
    "₹1,200",
    "3 hours",
    "16 GB",
    "100 degrees Celsius.",
])
def test_measurements_are_rejected(span):
    assert fp(span)


@pytest.mark.parametrize("span", [
    "221B Baker Street",
    "42 Wallaby Way",
    "12 M G Road",
    "Flat 4B, Rose Villa",
    "5 Park Street",
    "100 Feet Road",
    "100 Feet Road, Indiranagar",
    "1 Mile End Road",
    "25 Degrees Street",
    "30 Marine Drive",
    "12th Main, HSR Layout",
    "7 Sector 21",
    "10 Downing Street, London SW1A 2AA",
    "221 Baker Street 560001",
    "50 kg Colony",
    "Plot 14",
    "42 Wallaby",
])
def test_addresses_are_kept(span):
    assert not fp(span)


def test_known_tradeoff_leading_unit_word_without_any_cue():
    # Documented limitation: this partial span is rejected.
    assert fp("1 Mile End")


def test_apply_guard_only_touches_street_address_and_reports_rejections():
    text = (
        "It is 25 degrees Celsius. "
        "Call 25 Fahrenheit Hall. "
        "Meet at 221B Baker Street."
    )

    spans = [
        {
            "type": "street_address",
            "start": 6,
            "end": 24
        },
        {
            "type": "city",
            "start": 6,
            "end": 24
        },
        {
            "type": "street_address",
            "start": 59,
            "end": 76
        },
    ]

    kept, rejected = apply_guard(text, spans)

    assert len(rejected) == 1
    assert rejected[0]["start"] == 6
    assert rejected[0]["end"] == 24

    assert len(kept) == 2
    assert kept[0]["type"] == "city"
    assert kept[1]["type"] == "street_address"


def test_label_key_variant_and_empty_input():
    assert apply_guard("x", []) == ([], [])

    kept, rejected = apply_guard(
        "25 degrees Celsius",
        [{
            "label": "street_address",
            "start": 0,
            "end": 18
        }]
    )

    assert not kept
    assert len(rejected) == 1


def test_invalid_offsets_are_rejected():
    with pytest.raises(ValueError):
        apply_guard(
            "test",
            [{
                "type": "street_address",
                "start": -1,
                "end": 4
            }]
        )
