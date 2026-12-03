from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class StockLevel:
    sku: str
    on_hand: int
    on_order: int
    reserved: int
    minimum: int
    target: int


@dataclass(frozen=True)
class Reorder:
    sku: str
    quantity: int


def plan_reorder(inventory: Iterable[StockLevel]) -> list[Reorder]:
    """Plan replenishment quantities from current warehouse stock levels."""
    plans = []
    for item in inventory:
        if (min(item.on_hand, item.on_order, item.reserved, item.minimum) < 0
                or item.target < item.minimum):
            raise ValueError(f"invalid stock level: {item.sku}")
        available = item.on_hand + item.on_order
        if available < item.minimum:
            plans.append(Reorder(item.sku, item.target - available))
    return sorted(plans, key=lambda item: item.sku)
