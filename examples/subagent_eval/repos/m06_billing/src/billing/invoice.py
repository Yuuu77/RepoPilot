from billing.pricing import discounted_subtotal

def invoice_total(prices, discount_percent, shipping_fee):
    """Total including shipping after item discount."""
    if shipping_fee < 0:
        raise ValueError("negative shipping")
    return discounted_subtotal(prices, discount_percent) - shipping_fee
