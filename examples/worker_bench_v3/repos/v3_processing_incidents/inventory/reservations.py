from collections.abc import Iterable
from datetime import date

from .lots import eligible_lots
from .models import Allocation, Lot, Order, Reservation


def reserve_orders(orders: Iterable[Order], lots: Iterable[Lot], today: date) -> list[Reservation]:
    """Plan reservations in order against a single stock snapshot."""
    snapshot = list(lots)
    remaining = {lot.lot_id: lot.quantity for lot in snapshot}
    reservations = []
    for order in orders:
        allocations = []
        for line in order.lines:
            needed = line.quantity
            for lot in eligible_lots(snapshot, line.sku, today):
                amount = min(needed, remaining[lot.lot_id])
                if amount == 0:
                    continue
                remaining[lot.lot_id] -= amount
                allocations.append(Allocation(lot.lot_id, amount))
                needed -= amount
                if needed == 0:
                    break
            if needed:
                reservations.append(Reservation(order.order_ref, False))
                break
        else:
            reservations.append(Reservation(order.order_ref, True, tuple(allocations)))
    return reservations
