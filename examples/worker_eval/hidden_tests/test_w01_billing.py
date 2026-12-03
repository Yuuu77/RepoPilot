import pytest

from billing.pricing import Line, PriceQuote, quote_total
from billing.shipping import shipping_quote


def test_rounds_once_across_distinct_lines_and_quantities():
    lines = iter([Line("A", 137, 4), Line("B", 281, 1)])
    assert quote_total(lines, 17) == PriceQuote(829, 140, 689)


@pytest.mark.parametrize("cap, discount", [(None, 275), (0, 0), (90, 90), (400, 275)])
def test_coupon_caps(cap, discount):
    assert quote_total([Line("X", 1_100, 1)], 25, cap) == PriceQuote(1_100, discount, 1_100 - discount)


def test_empty_quote_and_full_discount():
    assert quote_total([], 100) == PriceQuote(0, 0, 0)
    assert quote_total([Line("X", 512, 1)], 100) == PriceQuote(512, 512, 0)


@pytest.mark.parametrize(
    "lines, coupon, cap",
    [
        ([Line("X", -1, 1)], 0, None),
        ([Line("X", 1, 0)], 0, None),
        ([], 101, None),
        ([], 0, -1),
    ],
)
def test_pricing_preserves_validation(lines, coupon, cap):
    with pytest.raises(ValueError):
        quote_total(lines, coupon, cap)


@pytest.mark.parametrize("subtotal, expected", [(14_999, 1_450), (15_000, 0), (15_001, 0)])
def test_shipping_threshold_is_inclusive(subtotal, expected):
    assert shipping_quote("regional", subtotal, 1_600) == expected


@pytest.mark.parametrize("weight, expected", [(1, 1_800), (1_000, 1_800), (1_001, 2_250),
                                             (2_000, 2_250), (2_001, 2_700)])
def test_shipping_charges_each_started_extra_kilo(weight, expected):
    assert shipping_quote("remote", 2_000, weight) == expected


@pytest.mark.parametrize("zone, subtotal, weight", [("unknown", 1, 1), ("local", -1, 100),
                                                   ("local", 20_000, 0)])
def test_shipping_preserves_validation(zone, subtotal, weight):
    with pytest.raises(ValueError):
        shipping_quote(zone, subtotal, weight)
