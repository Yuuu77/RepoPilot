from warehouse.allocation import Allocation, Lot, allocate
from warehouse.ledger import Movement, post_movements
from warehouse.replenishment import StockLevel, plan_replenishment


def test_warehouse_happy_path():
    assert allocate([Lot("middle", 7)], 3) == Allocation((("middle", 3),), 0)
    assert plan_replenishment([StockLevel("A", 1, 0, 3, 8, 1)]) == [("A", 7)]
    assert post_movements({"A": 3}, [Movement("add", "A", 2)]) == {"A": 5}
