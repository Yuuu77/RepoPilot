import pytest

from inventory.reorder import Reorder, StockLevel, plan_reorder
from inventory.reservations import Reservation, reserve


def test_reserve_aggregates_repeated_skus_before_deducting():
    stock = {"B": 8, "A": 9, "C": 1}
    items = iter([Reservation("A", 3), Reservation("B", 1), Reservation("A", 6)])
    assert reserve(stock, items) == {"A": 9, "B": 1}
    assert stock == {"A": 0, "B": 7, "C": 1}


@pytest.mark.parametrize(
    "later_rows",
    [
        [Reservation("Z", 1)],
        [Reservation("B", 0)],
        [Reservation("B", -1)],
        [Reservation("B", 2), Reservation("B", 2)],
    ],
)
def test_invalid_batch_rolls_back_every_sku(later_rows):
    stock = {"A": 5, "B": 3}
    with pytest.raises(ValueError):
        reserve(stock, [Reservation("A", 1), *later_rows])
    assert stock == {"A": 5, "B": 3}


def test_empty_batch_preserves_stock():
    stock = {"A": 5}
    assert reserve(stock, iter(())) == {}
    assert stock == {"A": 5}


def test_reorder_accounts_for_in_transit_and_reserved_units():
    assert plan_reorder([StockLevel("X", 8, 4, 5, 8, 12)]) == [Reorder("X", 5)]


def test_reorder_accounts_for_negative_availability():
    assert plan_reorder([StockLevel("B", 3, 0, 8, 2, 8)]) == [Reorder("B", 13)]


def test_reorders_at_minimum_but_excludes_zero_orders():
    levels = [StockLevel("A", 3, 3, 0, 6, 6), StockLevel("B", 3, 3, 0, 6, 10)]
    assert plan_reorder(levels) == [Reorder("B", 4)]


def test_reorder_priority_and_tie_break():
    levels = [StockLevel("Z", 2, 0, 0, 3, 10), StockLevel("A", 1, 0, 0, 2, 4),
              StockLevel("B", 1, 0, 0, 2, 9)]
    assert plan_reorder(iter(levels)) == [Reorder("B", 8), Reorder("Z", 8), Reorder("A", 3)]


@pytest.mark.parametrize("item", [StockLevel("A", 3, -1, 0, 2, 9), StockLevel("A", 3, 0, 0, 6, 5)])
def test_invalid_stock_level_is_rejected(item):
    with pytest.raises(ValueError):
        plan_reorder([item])
