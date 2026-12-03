def available(stock, sku):
    """Return available nonnegative integer count for SKU."""
    return stock.get(sku, 0)
