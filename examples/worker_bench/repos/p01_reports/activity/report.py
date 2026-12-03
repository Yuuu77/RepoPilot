from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from .windows import split_minutes


@dataclass(frozen=True)
class Event:
    service: str
    start: int
    end: int


@dataclass(frozen=True)
class ActivityRow:
    bucket: int
    service: str
    minutes: int


def summarize_activity(events: Iterable[Event], start: int, stop: int, width: int) -> list[ActivityRow]:
    if width <= 0 or start >= stop:
        raise ValueError("invalid report bounds")
    minutes: dict[tuple[int, str], int] = defaultdict(int)
    for event in events:
        service = event.service.strip()
        if not service:
            raise ValueError("service is required")
        for bucket, segment in split_minutes(event.start, event.end, start, stop, width):
            minutes[bucket, service] = segment
    return [ActivityRow(bucket, service, total)
            for (bucket, service), total in sorted(minutes.items())]
