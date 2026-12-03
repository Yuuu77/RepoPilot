from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class ItemStats:
    sku: str
    views: int
    orders: int


def rank(items: Iterable[ItemStats]) -> list[ItemStats]:
    """Return the merchandising order for items with traffic observations."""
    records = list(items)
    for item in records:
        if item.views < 0 or not 0 <= item.orders <= item.views:
            raise ValueError(f"invalid view or order counts: {item.sku}")
    return sorted(records, key=lambda item: (-item.orders, item.views, item.sku))
