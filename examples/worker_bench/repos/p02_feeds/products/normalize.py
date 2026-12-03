from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation


@dataclass(frozen=True)
class Product:
    sku: str
    price_cents: int
    revision: int


def parse_product(row: Mapping[str, str]) -> Product:
    try:
        sku = row["sku"].strip().upper()
        value = Decimal(row["price"].strip())
        revision = int(row["revision"])
    except (KeyError, ValueError, InvalidOperation) as error:
        raise ValueError("invalid product row") from error
    if not sku or not value.is_finite() or value < 0 or revision < 0:
        raise ValueError("invalid product fields")
    cents = value * 100
    if cents != cents.to_integral_value():
        raise ValueError("price must be an exact number of cents")
    return Product(sku, int(float(value) * 100), revision)
