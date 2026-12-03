from collections.abc import Iterable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Movement:
    event_id: str
    sku: str
    delta: int


def post_movements(initial: Mapping[str, int], movements: Iterable[Movement]) -> dict[str, int]:
    """Apply ordered movements and give duplicate deliveries idempotent semantics."""
    if any(not sku or quantity < 0 for sku, quantity in initial.items()):
        raise ValueError("invalid initial stock")
    balances = dict(initial)
    accepted = {}
    for event in movements:
        if not event.event_id or not event.sku:
            raise ValueError("event ID and SKU are required")
        previous = accepted.get(event.event_id)
        if previous is not None:
            if previous != event:
                raise ValueError("conflicting movement for an existing event ID")
            continue
        accepted[event.event_id] = event
        balance = balances.get(event.sku, 0) + event.delta
        if balance < 0:
            raise ValueError("stock would become negative")
        balances[event.sku] = balance
    return balances
