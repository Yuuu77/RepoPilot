import pytest
from stock.orders import reserve
from stock.storage import available

def test_exact_stock():
    stock = {"apple": 3}
    assert reserve(stock, "apple", 3) is True
    assert stock["apple"] == 0

def test_partial_stock():
    stock = {"apple": 8}
    assert reserve(stock, "apple", 2) is True
    assert available(stock, "apple") == 6

def test_insufficient_does_not_modify():
    stock = {"apple": 1}
    assert reserve(stock, "apple", 2) is False
    assert stock == {"apple": 1}

def test_missing_item():
    stock = {}
    assert reserve(stock, "missing", 1) is False
    assert stock == {}

def test_bad_quantity():
    with pytest.raises(ValueError): reserve({"apple": 2}, "apple", 0)
