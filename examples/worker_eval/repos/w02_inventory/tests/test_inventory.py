from inventory.reorder import Reorder, StockLevel, plan_reorder
from inventory.reservations import Reservation, reserve


def test_reserve_all_available_units():
    stock = {"A": 6}
    assert reserve(stock, [Reservation("A", 6)]) == {"A": 6}
    assert stock == {"A": 0}


def test_reorder_at_minimum():
    assert plan_reorder([StockLevel("A", 3, 2, 0, 5, 9)]) == [Reorder("A", 4)]
