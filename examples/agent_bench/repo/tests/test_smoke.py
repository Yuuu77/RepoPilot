from datetime import datetime, timedelta, timezone

from parcelops.grace import is_in_grace
from parcelops.intake import receive_scan
from parcelops.labels import unique_labels
from parcelops.manifest import build_manifest
from parcelops.picklist import list_page
from parcelops.schedule import format_local_minute
from parcelops.totals import merge_scan_counts


def test_first_scan_is_queued():
    pending = []
    event = {"kind": "scan", "depot": "SZ", "scan_id": "X17", "attempt_id": "A01"}
    assert receive_scan(event, pending) is True
    assert pending[0]["status"] == "pending"


def test_first_picklist_page():
    page, cursor = list_page([{"seq": 2}, {"seq": 1}, {"seq": 3}], limit=2)
    assert page == [{"seq": 1}, {"seq": 2}]
    assert cursor == 2


def test_manifest_without_cutoff():
    rows = [
        {"depot": "N", "shipment_id": "B01", "state": "ready"},
        {"depot": "N", "shipment_id": "B02", "state": "held"},
    ]
    assert build_manifest(rows, "N") == ["B01"]
    assert format_local_minute("2026-11-03T16:20:41+08:00") == "16:20"


def test_label_and_count_happy_path():
    assert unique_labels(["sz", "hk", "sz"]) == ["SZ", "HK"]
    assert merge_scan_counts([("N", 3), ("S", 1)]) == {"N": 3, "S": 1}


def test_middle_of_grace_period():
    scheduled = datetime(2026, 11, 3, 8, tzinfo=timezone.utc)
    assert is_in_grace(scheduled, scheduled + timedelta(minutes=1), minutes=2)
