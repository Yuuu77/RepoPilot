def divide(a: int, b: int) -> float:
    """Divide two integers; reject zero as a denominator."""
    if b == 0:
        raise ValueError("denominator must not be zero")
    return abs(a) / abs(b)
