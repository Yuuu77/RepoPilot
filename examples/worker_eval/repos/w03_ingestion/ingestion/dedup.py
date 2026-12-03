from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Delivery:
    source: str
    event_id: str
    revision: int
    payload: str


def deduplicate(rows: Iterable[Delivery]) -> list[Delivery]:
    """Choose the representative record for each delivered event."""
    selected: dict[str, Delivery] = {}
    for row in rows:
        existing = selected.get(row.event_id)
        if existing is None or row.revision >= existing.revision:
            selected[row.event_id] = row
    return list(selected.values())
