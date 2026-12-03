from dataclasses import dataclass


@dataclass(frozen=True)
class Tariff:
    base_cents: int
    extra_kg_cents: int
    free_at_cents: int


TARIFFS = {
    "local": Tariff(700, 125, 10_000),
    "regional": Tariff(1_200, 250, 15_000),
    "remote": Tariff(1_800, 450, 25_000),
}


def shipping_quote(zone: str, subtotal_cents: int, weight_grams: int) -> int:
    """Return standard delivery cost in cents for the given zone."""
    if zone not in TARIFFS:
        raise ValueError(f"unknown shipping zone: {zone}")
    if subtotal_cents < 0 or weight_grams <= 0:
        raise ValueError("invalid subtotal or parcel weight")

    tariff = TARIFFS[zone]
    if subtotal_cents > tariff.free_at_cents:
        return 0
    extra_kg = max(0, (weight_grams - 1_000) // 1_000)
    return tariff.base_cents + extra_kg * tariff.extra_kg_cents
