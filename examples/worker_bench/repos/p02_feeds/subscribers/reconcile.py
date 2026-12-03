from collections.abc import Iterable, Mapping

from .parse import Subscriber, parse_subscriber


def reconcile_subscribers(rows: Iterable[Mapping[str, str]]) -> list[Subscriber]:
    selected: dict[str, Subscriber] = {}
    for row in rows:
        current = parse_subscriber(row)
        previous = selected.get(current.email)
        if previous is None or current.revision > previous.revision:
            selected[current.email] = current
    return list(selected.values())
