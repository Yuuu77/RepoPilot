def email_subject(order_id: str, labels: list[str]) -> str:
    cleaned = []
    for label in labels:
        normalized = label.strip().lower()
        if normalized and normalized not in cleaned:
            cleaned.append(normalized)
    heading = f"[{order_id}]"
    return f"{heading} {', '.join(cleaned)}" if cleaned else heading
