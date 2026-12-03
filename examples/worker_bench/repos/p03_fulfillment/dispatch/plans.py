from collections.abc import Iterable
from dataclasses import dataclass, field

from .limits import Limits, can_add, validate_limits


@dataclass(frozen=True)
class Parcel:
    code: str
    destination: str
    grams: int


@dataclass(frozen=True)
class Shipment:
    destination: str
    parcel_codes: tuple[str, ...]
    grams: int


@dataclass
class _Draft:
    codes: list[str] = field(default_factory=list)
    grams: int = 0


def plan_shipments(parcels: Iterable[Parcel], limits: Limits) -> list[Shipment]:
    validate_limits(limits)
    destinations: dict[str, list[_Draft]] = {}
    for parcel in parcels:
        destination = parcel.destination.strip()
        if not destination or not can_add(0, 0, parcel.grams, limits):
            raise ValueError("invalid destination or oversized parcel")
        drafts = destinations.setdefault(destination, [])
        if not drafts or not can_add(len(drafts[-1].codes), drafts[-1].grams, parcel.grams, limits):
            drafts.append(_Draft())
        draft = drafts[-1]
        draft.codes.append(parcel.code)
        draft.grams += parcel.grams
    return [
        Shipment(destination, tuple(draft.codes), draft.grams)
        for destination, drafts in sorted(destinations.items()) for draft in drafts
    ]
