def packing_fee_cents(items: int) -> int:
    """Charge 250 cents per box of up to four items."""
    if items < 0:
        raise ValueError("items must be non-negative")
    boxes = (items + 3) // 4
    return boxes * 250
