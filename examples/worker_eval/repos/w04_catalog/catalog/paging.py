from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Page:
    items: tuple[str, ...]
    next_cursor: str | None


def paginate(items: Sequence[str], cursor: str | None, limit: int) -> Page:
    """Fetch a page from an already ordered sequence of unique item IDs."""
    if not 1 <= limit <= 50:
        raise ValueError("limit must be between 1 and 50")

    start = 0
    if cursor is not None:
        try:
            start = items.index(cursor)
        except ValueError as error:
            raise ValueError(f"unknown cursor: {cursor}") from error
    selected = tuple(items[start:start + limit])
    next_cursor = selected[-1] if len(selected) == limit else None
    return Page(selected, next_cursor)
