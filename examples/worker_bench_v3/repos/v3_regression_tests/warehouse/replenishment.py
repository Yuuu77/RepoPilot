from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class StockLevel:
    sku: str
    on_hand: int
    incoming: int
    reorder_at: int
    target: int
    case_size: int


def plan_replenishment(levels: Iterable[StockLevel]) -> list[tuple[str, int]]:
    """Return per-SKU supplier orders in whole cases, expressed in units."""
    orders = []
    seen = set()
    for level in levels:
        if not level.sku or level.sku in seen:
            raise ValueError("SKU values must be nonempty and unique")
        if min(level.on_hand, level.incoming, level.reorder_at) < 0:
            raise ValueError("stock and reorder quantities must be non-negative")
        if level.target <= level.reorder_at or level.case_size <= 0:
            raise ValueError("target must exceed reorder_at and case_size must be positive")
        seen.add(level.sku)
        projected = level.on_hand + level.incoming
        if projected <= level.reorder_at:
            needed = level.target - projected
            cases = (needed + level.case_size - 1) // level.case_size
            orders.append((level.sku, cases * level.case_size))
    return sorted(orders)
