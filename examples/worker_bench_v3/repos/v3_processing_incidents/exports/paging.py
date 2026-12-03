from collections.abc import Iterable

from .cursor import decode_cursor, encode_cursor
from .models import Page, Row


def export_page(rows: Iterable[Row], size: int, after: str | None = None) -> Page:
    """Find a stable page from a snapshot of export rows."""
    if size <= 0:
        raise ValueError("Page size must be positive.")

    resume = decode_cursor(after) if after is not None else None
    visible = sorted((row for row in rows if not row.deleted), key=lambda row: row.key)
    if resume is not None:
        visible = [row for row in visible if row.updated_at > resume[0]]

    selected = tuple(visible[:size])
    next_cursor = encode_cursor(selected[-1].key) if len(selected) == size else None
    return Page(selected, next_cursor)
