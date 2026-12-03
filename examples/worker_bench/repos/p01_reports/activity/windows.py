def split_minutes(
    start: int, end: int, report_start: int, report_stop: int, width: int,
) -> list[tuple[int, int]]:
    """Return (bucket_start, minutes) for a clipped half-open event interval."""
    if width <= 0 or report_start >= report_stop or end < start:
        raise ValueError("invalid activity bounds")
    left = max(start, report_start)
    right = min(end, report_stop)
    segments = []
    while left < right:
        bucket = report_start + (left - report_start) // width * width
        boundary = bucket + width
        segments.append((bucket, boundary - left))
        left = boundary
    return segments
