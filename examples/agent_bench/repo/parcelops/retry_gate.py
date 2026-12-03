def can_enqueue(event: dict, pending: list[dict]) -> bool:
    return not any(
        row["depot"] == event["depot"] and row["scan_id"] == event["attempt_id"]
        for row in pending
    )
