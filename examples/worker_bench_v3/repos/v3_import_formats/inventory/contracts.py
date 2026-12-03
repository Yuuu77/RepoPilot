from dataclasses import dataclass
from datetime import datetime
import re


@dataclass(frozen=True, slots=True)
class Movement:
    reference: str
    sku: str
    warehouse: str
    delta: int
    at: datetime


class ImportIssue(ValueError):
    """A vendor input error with a source-relative position."""

    def __init__(self, source: str, record: int, detail: str):
        self.source = source
        self.record = record
        super().__init__(f"{source} record {record}: {detail}")


def required_text(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a nonempty string")
    return value.strip()


def inventory_code(value: object) -> str:
    value = required_text(value).upper()
    if re.fullmatch(r"[A-Z0-9-]+", value) is None:
        raise ValueError("inventory codes use letters, digits and hyphens")
    return value


def decimal_units(value: object) -> int:
    value = required_text(value)
    if re.fullmatch(r"[0-9]+", value) is None or int(value) < 1:
        raise ValueError("expected positive decimal units")
    return int(value)


def add_movement(movement: Movement, seen: set[str]) -> None:
    if movement.reference in seen:
        raise ValueError(f"duplicate reference {movement.reference!r}")
    seen.add(movement.reference)
