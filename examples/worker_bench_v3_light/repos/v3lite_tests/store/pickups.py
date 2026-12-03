from collections.abc import Iterable


def pickup_order_ids(statuses: Iterable[tuple[str, bool]]) -> list[str]:
    """Return distinct ready order IDs in the order they first became ready."""
    ready_ids: list[str] = []
    seen: set[str] = set()
    for order_id, ready in statuses:
        if ready and order_id not in seen:
            ready_ids.append(order_id)
            seen.add(order_id)
    return ready_ids
