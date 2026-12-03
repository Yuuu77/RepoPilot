from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Window:
    start: int
    end: int
    count: int


def count_windows(timestamps: Iterable[int], start: int, stop: int, width: int) -> list[Window]:
    """Return a series of counts for successive time windows."""
    if width <= 0 or start >= stop:
        raise ValueError("invalid window bounds")

    counts = dict.fromkeys(range(start, stop, width), 0)
    for timestamp in timestamps:
        if not start <= timestamp <= stop:
            continue
        bucket_start = timestamp - timestamp % width
        if bucket_start in counts:
            counts[bucket_start] += 1
    return [Window(bound, bound + width, count) for bound, count in counts.items()]
