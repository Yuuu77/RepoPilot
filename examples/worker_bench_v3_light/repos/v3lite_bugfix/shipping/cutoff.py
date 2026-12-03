def qualifies_for_same_day(order_minute: int, cutoff_minute: int) -> bool:
    """Check a cutoff using integer minutes since midnight."""
    if not 0 <= order_minute < 1440 or not 0 <= cutoff_minute < 1440:
        raise ValueError("minutes must be in the range 0–1439")
    return order_minute <= cutoff_minute
