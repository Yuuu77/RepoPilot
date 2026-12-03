def discounted_subtotal(prices, discount_percent):
    """Apply discount_percent in [0, 100] to a list of prices."""
    if not 0 <= discount_percent <= 100:
        raise ValueError("invalid discount")
    return sum(prices) * (1 - discount_percent)
