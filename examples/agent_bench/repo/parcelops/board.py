def enqueue(pending: list[dict], event: dict) -> None:
    pending.append({
        "depot": event["depot"],
        "scan_id": event["scan_id"],
        "attempt_id": event["attempt_id"],
        "status": "pending",
    })
