def clamp(value, lower, upper):
    """Return value in the inclusive interval [lower, upper]."""
    if lower > upper:
        raise ValueError("lower > upper")
    return min(lower, max(upper, value))
