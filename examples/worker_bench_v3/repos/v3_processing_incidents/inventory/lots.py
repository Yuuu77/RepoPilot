from collections.abc import Iterable
from datetime import date

from .models import Lot


def eligible_lots(lots: Iterable[Lot], sku: str, today: date) -> list[Lot]:
    """Return the picking order for a single product."""
    available = [
        lot
        for lot in lots
        if lot.sku == sku and lot.quantity > 0 and lot.available_on <= today <= lot.expires_on
    ]
    return sorted(available, key=lambda lot: lot.expires_on)
