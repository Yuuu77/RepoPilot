from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Lot:
    code: str
    on_hand: int
    reserved: int = 0
    priority: int = 0
    quarantined: bool = False


@dataclass(frozen=True)
class Allocation:
    picks: tuple[tuple[str, int], ...]
    unfilled: int


def allocate(lots: Iterable[Lot], requested: int) -> Allocation:
    """Reserve up to requested units from ordered eligible lots."""
    if requested < 0:
        raise ValueError("requested units must be non-negative")
    eligible = []
    seen = set()
    for lot in lots:
        if not lot.code or lot.code in seen:
            raise ValueError("lot codes must be nonempty and unique")
        if not 0 <= lot.reserved <= lot.on_hand:
            raise ValueError("reserved units must fit the stock on hand")
        seen.add(lot.code)
        if not lot.quarantined:
            eligible.append(lot)

    picks = []
    remaining = requested
    for lot in sorted(eligible, key=lambda lot: lot.priority):
        available = lot.on_hand - lot.reserved
        take = min(remaining, available)
        if take:
            picks.append((lot.code, take))
            remaining -= take
        if not remaining:
            break
    return Allocation(tuple(picks), remaining)
