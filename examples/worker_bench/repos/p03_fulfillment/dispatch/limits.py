from dataclasses import dataclass


@dataclass(frozen=True)
class Limits:
    max_count: int
    max_grams: int


def validate_limits(limits: Limits) -> None:
    if limits.max_count <= 0 or limits.max_grams <= 0:
        raise ValueError("shipment limits must be positive")


def can_add(count: int, grams: int, next_weight: int, limits: Limits) -> bool:
    validate_limits(limits)
    if count < 0 or grams < 0 or next_weight <= 0:
        raise ValueError("invalid parcel count or weight")
    return count + 1 <= limits.max_count and grams + next_weight < limits.max_grams
