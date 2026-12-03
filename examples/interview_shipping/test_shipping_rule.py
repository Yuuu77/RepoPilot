from shop import shipping
from shop.cart import checkout_total, shipping_message


def test_above_free_shipping_minimum():
    assert shipping_message(81) == "已包邮"
    assert shipping.shipping_fee(81) == 0


def test_cart_and_checkout_follow_shared_minimum(monkeypatch):
    monkeypatch.setattr(shipping, "FREE_SHIPPING_MINIMUM", 90)

    assert shipping_message(89) == "再买1元包邮"
    assert checkout_total(89) == 99
    assert shipping_message(90) == "已包邮"
    assert checkout_total(90) == 90
