from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Product:
    sku: str
    name: str
    description: str
    tags: tuple[str, ...]
    active: bool = True


def search(
    products: Iterable[Product], query: str, tags: Iterable[str] = (),
) -> list[Product]:
    """Filter products using the search text and optional category tags."""
    terms = query.casefold().split()
    wanted_tags = {tag.casefold() for tag in tags}
    matches = []
    for product in products:
        if not product.active:
            continue
        text = product.name.casefold()
        if terms and not any(term in text for term in terms):
            continue
        product_tags = {tag.casefold() for tag in product.tags}
        if wanted_tags and not wanted_tags.intersection(product_tags):
            continue
        matches.append(product)
    return matches
