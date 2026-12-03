import pytest
from billing.pricing import discounted_subtotal
from billing.invoice import invoice_total

def test_discount_percent():
    assert discounted_subtotal([80, 20], 25) == 75

def test_zero_discount():
    assert discounted_subtotal([10, 5], 0) == 15

def test_max_discount():
    assert discounted_subtotal([10], 100) == 0

def test_invoice_adds_shipping():
    assert invoice_total([80, 20], 25, 10) == 85

def test_invoice_zero_items():
    assert invoice_total([], 0, 7) == 7

def test_negative_shipping_rejected():
    with pytest.raises(ValueError): invoice_total([2], 0, -1)
