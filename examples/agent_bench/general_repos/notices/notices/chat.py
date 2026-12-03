def chat_payload(order_id: str, labels: list[str]) -> dict:
    cleaned = []
    for label in labels:
        normalized = label.strip().lower()
        if normalized and normalized not in cleaned:
            cleaned.append(normalized)
    return {"order_id": order_id, "labels": cleaned, "notify": "urgent" in cleaned}
