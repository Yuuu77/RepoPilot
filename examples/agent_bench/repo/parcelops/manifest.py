def build_manifest(rows: list[dict], depot: str) -> list[str]:
    return [row["shipment_id"] for row in rows
            if row["depot"] == depot and row["state"] == "ready"]
