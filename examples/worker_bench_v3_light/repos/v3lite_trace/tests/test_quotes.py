from refunds import quote_refund
from shipping import quote_shipping


def test_standard_delivery_quote():
    assert quote_shipping(1200, False) == {"service": "standard", "fee_cents": 595}


def test_refund_quote_for_recent_purchase():
    assert quote_refund(1000, 2) == {"percent": 90, "refund_cents": 900}
