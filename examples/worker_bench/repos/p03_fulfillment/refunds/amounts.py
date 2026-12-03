def refund_amount(paid_cents: int, units: int, offset: int, quantity: int) -> int:
    """Sum the paid cents assigned to purchased units [offset, offset + quantity)."""
    if paid_cents < 0 or units <= 0 or offset < 0 or quantity <= 0 or offset + quantity > units:
        raise ValueError("refund range is outside the purchase")
    unit_price, extra_cents = divmod(paid_cents, units)
    extra = min(quantity, extra_cents)
    return unit_price * quantity + extra
