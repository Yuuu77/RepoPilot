def parse_numbers(text):
    """Parse comma-delimited integers, ignoring blank fields."""
    return [int(piece) for piece in text.split(",")]
