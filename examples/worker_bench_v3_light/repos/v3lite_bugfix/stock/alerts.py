from collections.abc import Mapping


def reorder_alerts(stock: Mapping[str, int], threshold: int) -> list[str]:
    """Return the SKUs that need replenishment."""
    if threshold < 0 or any(quantity < 0 for quantity in stock.values()):
        raise ValueError("stock and threshold must be non-negative")
    return [sku for sku, quantity in stock.items() if quantity < threshold]
