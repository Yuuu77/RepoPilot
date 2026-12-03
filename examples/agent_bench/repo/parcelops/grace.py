from datetime import datetime


def is_in_grace(scheduled: datetime, scanned: datetime, *, minutes: int = 15) -> bool:
    if minutes < 0:
        raise ValueError("minutes must be nonnegative")
    elapsed_seconds = (scanned - scheduled).total_seconds()
    return 0 <= elapsed_seconds <= minutes * 60
