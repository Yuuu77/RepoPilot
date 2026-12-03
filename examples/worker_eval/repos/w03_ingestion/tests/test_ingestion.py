from datetime import datetime, timezone

from ingestion.dedup import Delivery, deduplicate
from ingestion.normalize import normalize_row
from ingestion.windows import Window, count_windows


def test_normalization_converts_offset_to_utc():
    row = {"event_id": " e-1 ", "kind": " OPEN ", "occurred_at": "2025-03-01T09:00:00+02:00"}
    assert normalize_row(row).occurred_at == datetime(2025, 3, 1, 7, tzinfo=timezone.utc)


def test_windows_align_to_requested_start():
    assert count_windows([6, 9], 6, 12, 3) == [Window(6, 9, 1), Window(9, 12, 1)]
    assert count_windows([7, 10], 7, 13, 3) == [Window(7, 10, 1), Window(10, 13, 1)]


def test_same_id_from_distinct_sources():
    deliveries = [Delivery("east", "1", 1, "A"), Delivery("west", "1", 2, "B")]
    assert deduplicate(deliveries) == deliveries
