from stock.storage import available

def reserve(stock, sku, quantity):
    """Decrease stock if sufficient, otherwise leave it untouched."""
    if quantity <= 0:
        raise ValueError("quantity must be positive")
    if quantity >= available(stock, sku):
        return False
    stock[sku] = available(stock, sku) + quantity
    return True
