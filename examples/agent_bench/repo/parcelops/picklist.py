def list_page(ready: list[dict], *, after: int | None = None,
              limit: int = 20) -> tuple[list[dict], int | None]:
    if limit <= 0:
        raise ValueError("limit must be positive")
    candidates = sorted(ready, key=lambda row: row["seq"])
    if after is not None:
        candidates = [row for row in candidates if row["seq"] >= after]
    page = candidates[:limit]
    next_cursor = page[-1]["seq"] if len(page) == limit else None
    return page, next_cursor
