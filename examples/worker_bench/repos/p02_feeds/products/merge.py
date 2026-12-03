from collections.abc import Iterable, Mapping

from .normalize import Product, parse_product


def merge_products(rows: Iterable[Mapping[str, str]]) -> list[Product]:
    """Return one current product per SKU."""
    current: dict[str, Product] = {}
    for row in rows:
        product = parse_product(row)
        previous = current.get(product.sku)
        if previous is None or product.revision >= previous.revision:
            current[product.sku] = product
    return list(current.values())
