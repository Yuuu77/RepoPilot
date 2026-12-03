def unique_labels(labels: list[str | None]) -> list[str]:
    seen = set()
    cleaned = []
    for label in labels:
        if not label or label in seen:
            continue
        seen.add(label)
        cleaned.append(label.strip().upper())
    return cleaned
