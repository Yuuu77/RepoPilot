from datetime import datetime, timezone

import pytest

from ingestion.dedup import Delivery, deduplicate
from ingestion.normalize import NormalizedEvent, normalize_row
from ingestion.windows import Window, count_windows


@pytest.mark.parametrize(
    "timestamp, expected",
    [
        ("2025-01-01T00:15:00+05:30", datetime(2024, 12, 31, 18, 45, tzinfo=timezone.utc)),
        ("2024-12-31T23:45:00-03:30", datetime(2025, 1, 1, 3, 15, tzinfo=timezone.utc)),
        ("2025-01-03T12:00:03.050Z", datetime(2025, 1, 3, 12, 0, 3, 50_000, tzinfo=timezone.utc)),
    ],
)
def test_normalizes_timestamp_and_preserves_instant(timestamp, expected):
    event = normalize_row({"event_id": " ABC ", "kind": " VIEW ", "occurred_at": timestamp})
    assert event == NormalizedEvent("ABC", "view", expected)
    assert event.occurred_at.tzinfo is timezone.utc


@pytest.mark.parametrize("timestamp", ["2025-01-01T12:34:56", "2025-01-01", "invalid"])
def test_rejects_naive_or_invalid_time(timestamp):
    with pytest.raises(ValueError):
        normalize_row({"event_id": "1", "kind": "view", "occurred_at": timestamp})


def test_missing_field_is_rejected():
    with pytest.raises(ValueError):
        normalize_row({"event_id": "1", "kind": "view"})


def test_window_alignment_and_boundary_counts():
    stamps = iter([4, 5, 5, 8, 9, 12, 13, 15, 16, 19])
    assert count_windows(stamps, 5, 16, 4) == [
        Window(5, 9, 3), Window(9, 13, 2), Window(13, 16, 2),
    ]


def test_last_partial_window_excludes_stop():
    assert count_windows([0, 24, 25], 0, 25, 10) == [
        Window(0, 10, 1), Window(10, 20, 0), Window(20, 25, 1),
    ]


def test_empty_windows_are_returned():
    assert count_windows([], 5, 8, 2) == [Window(5, 7, 0), Window(7, 8, 0)]


@pytest.mark.parametrize("start, stop, width", [(1, 1, 1), (3, 2, 1), (0, 1, 0)])
def test_invalid_window_bounds_are_rejected(start, stop, width):
    with pytest.raises(ValueError):
        count_windows([], start, stop, width)


def test_dedup_never_combines_different_sources():
    first = Delivery("feed-a", "X", 1, "a")
    other = Delivery("feed-b", "X", 99, "b")
    updated = Delivery("feed-a", "X", 2, "c")
    assert deduplicate(iter([first, other, updated])) == [updated, other]


def test_dedup_keeps_first_tie_and_first_key_position():
    initial = Delivery("feed", "99", 1, "old")
    other = Delivery("feed", "1", 9, "other")
    newest = Delivery("feed", "99", 3, "new")
    tie = Delivery("feed", "99", 3, "alternative")
    lower = Delivery("feed", "99", 2, "late old")
    assert deduplicate([initial, other, newest, tie, lower]) == [newest, other]


def test_empty_delivery_stream():
    assert deduplicate([]) == []
