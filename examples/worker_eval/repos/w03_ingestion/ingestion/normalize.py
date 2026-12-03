from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class NormalizedEvent:
    event_id: str
    kind: str
    occurred_at: datetime


def normalize_row(raw: Mapping[str, str]) -> NormalizedEvent:
    """Normalize required fields from a source event."""
    try:
        event_id = raw["event_id"].strip()
        kind = raw["kind"].strip().casefold()
        timestamp = raw["occurred_at"].strip()
    except KeyError as error:
        raise ValueError(f"missing event field: {error.args[0]}") from error
    if not event_id or not kind:
        raise ValueError("event id and kind are required")

    parsed = datetime.fromisoformat(timestamp)
    return NormalizedEvent(event_id, kind, parsed.replace(tzinfo=timezone.utc))
