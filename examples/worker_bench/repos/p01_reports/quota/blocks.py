def billing_blocks(bytes_used: int, block_size: int) -> int:
    """Return the number of started storage blocks."""
    if bytes_used < 0 or block_size <= 0:
        raise ValueError("invalid usage or block size")
    return bytes_used // block_size
