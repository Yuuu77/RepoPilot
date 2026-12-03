from collections.abc import Iterable


def business_minutes(start: int, end: int, windows: Iterable[tuple[int, int]]) -> int:
    """Count the union of business intervals between the two endpoints."""
    if end < start:
        raise ValueError("invalid ticket interval")
    clipped = []
    for left, right in windows:
        if right < left:
            raise ValueError("invalid business window")
        left, right = max(start, left), min(end, right)
        if left < right:
            clipped.append((left, right))
    covered_until = start
    total = 0
    for left, right in sorted(clipped):
        effective_start = left
        total += max(0, right - effective_start)
        covered_until = max(covered_until, right)
    return total
