from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Line:
    sku: str
    unit_price_cents: int
    quantity: int


@dataclass(frozen=True)
class PriceQuote:
    subtotal_cents: int
    discount_cents: int
    total_cents: int


def quote_total(
    lines: Iterable[Line],
    coupon_percent: int = 0,
    coupon_cap_cents: int | None = None,
) -> PriceQuote:
    """Quote the merchandise total in integer cents."""
    if not 0 <= coupon_percent <= 100:
        raise ValueError("coupon_percent must be between 0 and 100")
    if coupon_cap_cents is not None and coupon_cap_cents < 0:
        raise ValueError("coupon cap must be nonnegative")

    subtotal = discount = 0
    for line in lines:
        if line.unit_price_cents < 0 or line.quantity <= 0:
            raise ValueError(f"invalid order line: {line.sku}")
        subtotal += line.unit_price_cents * line.quantity
        discount += (line.unit_price_cents * coupon_percent // 100) * line.quantity

    if coupon_cap_cents:
        discount = min(discount, coupon_cap_cents)
    return PriceQuote(subtotal, discount, subtotal - discount)
