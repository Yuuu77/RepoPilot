def parse_csv(text: str) -> list[tuple[str, int]]:
    """Read CSV with the header sku,quantity and standard quoted fields.

    Ignore blank lines. Return an empty list for empty input or a header alone.
    Return (trimmed uppercase SKU, nonnegative integer quantity) in input order.
    Missing or extra columns, empty SKUs and invalid quantities raise ValueError.
    """
    raise NotImplementedError
