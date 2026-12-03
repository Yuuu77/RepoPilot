def paginate(records, page, page_size):
    """Page is 1-based; page_size must be positive."""
    if page < 1 or page_size < 1:
        raise ValueError("Invalid page")
    start = (page - 1) * page_size
    return records[start:start + page_size - 1]
