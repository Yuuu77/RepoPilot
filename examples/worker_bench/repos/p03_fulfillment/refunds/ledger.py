from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .amounts import refund_amount


@dataclass(frozen=True)
class Purchase:
    paid_cents: int
    units: int
    returned: int = 0


@dataclass(frozen=True)
class ReturnRequest:
    sku: str
    quantity: int


@dataclass(frozen=True)
class Refund:
    sku: str
    quantity: int
    cents: int


def approve_returns(
    purchases: Mapping[str, Purchase], requests: Iterable[ReturnRequest],
) -> list[Refund]:
    offsets = {}
    approved = []
    for request in requests:
        purchase = purchases.get(request.sku)
        if purchase is None:
            raise ValueError("unknown purchase SKU")
        offset = purchase.returned
        amount = refund_amount(purchase.paid_cents, purchase.units, offset, request.quantity)
        approved.append(Refund(request.sku, request.quantity, amount))
        offsets[request.sku] = offset + request.quantity
    return approved
