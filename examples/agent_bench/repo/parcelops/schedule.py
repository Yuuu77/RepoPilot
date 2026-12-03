from datetime import datetime


def format_local_minute(value: str) -> str:
    """Render a schedule as entered by an operator."""
    return datetime.fromisoformat(value).strftime("%H:%M")
