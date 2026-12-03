from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Reservation:
    sku: str
    quantity: int


def reserve(stock: dict[str, int], requests: Iterable[Reservation]) -> dict[str, int]:
    """Deduct quantities from the supplied stock and return the reservation totals."""
    reserved: dict[str, int] = {}
    for request in requests:
        sku = request.sku
        if request.quantity <= 0:
            raise ValueError(f"quantity must be positive: {sku}")
        if sku not in stock:
            raise ValueError(f"unknown SKU: {sku}")
        if request.quantity >= stock[sku]:
            raise ValueError(f"not enough stock: {sku}")
        stock[sku] -= request.quantity
        reserved[sku] = reserved.get(sku, 0) + request.quantity
    return reserved
