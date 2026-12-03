from billing.pricing import Line, PriceQuote, quote_total
from billing.shipping import shipping_quote


def test_coupon_is_rounded_on_the_quote():
    assert quote_total([Line("A", 199, 3)], 15) == PriceQuote(597, 89, 508)


def test_shipping_at_free_threshold():
    assert shipping_quote("local", 10_000, 1_350) == 0
