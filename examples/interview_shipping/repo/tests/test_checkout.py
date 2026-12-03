from shop.cart import checkout_total, shipping_message


def test_below_free_shipping_minimum():
    assert shipping_message(79) == "再买1元包邮"
    assert checkout_total(79) == 89


def test_at_free_shipping_minimum():
    assert shipping_message(80) == "已包邮"
    assert checkout_total(80) == 80
