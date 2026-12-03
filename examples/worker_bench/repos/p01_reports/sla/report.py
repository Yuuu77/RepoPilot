from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .clock import business_minutes


@dataclass(frozen=True)
class Ticket:
    ticket_id: str
    opened: int
    closed: int | None
    limit: int


@dataclass(frozen=True)
class SlaRow:
    ticket_id: str
    minutes: int
    breach: bool


def summarize_sla(
    tickets: Iterable[Ticket], schedule: Sequence[tuple[int, int]], now: int,
) -> list[SlaRow]:
    rows = []
    for ticket in tickets:
        if ticket.limit < 0 or (ticket.closed is not None and ticket.closed < ticket.opened):
            raise ValueError("invalid ticket")
        if ticket.opened > now:
            continue
        end = now if ticket.closed is None else ticket.closed
        minutes = business_minutes(ticket.opened, end, schedule)
        rows.append(SlaRow(ticket.ticket_id, minutes, minutes > ticket.limit))
    return sorted(rows, key=lambda row: row.ticket_id)
