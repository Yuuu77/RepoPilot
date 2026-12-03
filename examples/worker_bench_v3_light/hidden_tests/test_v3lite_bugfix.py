import pytest

from shipping.cutoff import qualifies_for_same_day
from stock.alerts import reorder_alerts


def test_stock_reorder_threshold_preserves_input_order():
    assert reorder_alerts({"Z": 8, "K": 9, "A": 4}, 8) == ["Z", "A"]


def test_zero_stock_at_zero_reorder_threshold():
    assert reorder_alerts({"in-stock": 1, "empty": 0}, 0) == ["empty"]


def test_negative_inventory_is_invalid():
    with pytest.raises(ValueError):
        reorder_alerts({"broken": -1}, 4)


@pytest.mark.parametrize("order_minute,expected", [(749, True), (750, False), (751, False)])
def test_dispatch_cutoff_is_exclusive(order_minute, expected):
    assert qualifies_for_same_day(order_minute, 750) is expected


@pytest.mark.parametrize("order_minute,cutoff_minute", [(-1, 1), (10, 1440)])
def test_out_of_range_minutes_are_invalid(order_minute, cutoff_minute):
    with pytest.raises(ValueError):
        qualifies_for_same_day(order_minute, cutoff_minute)
