def parse_jsonl(text: str) -> list[tuple[str, int]]:
    """Read one JSON object with sku and quantity per nonblank line.

    Return (trimmed uppercase SKU, nonnegative integer quantity) in input order.
    Ignore other object fields. Empty input returns an empty list. Bad JSON,
    missing fields, empty or non-string SKUs and invalid quantities raise
    ValueError. Quantities must be JSON integers excluding booleans.
    """
    raise NotImplementedError
