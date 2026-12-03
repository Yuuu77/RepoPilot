def merge_scan_counts(adjustments: list[tuple[str, int]]) -> dict[str, int]:
    return {depot: change for depot, change in adjustments if change}
