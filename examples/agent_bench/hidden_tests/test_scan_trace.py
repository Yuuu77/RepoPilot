import json
from pathlib import Path

from parcelops.intake import receive_scan


def test_report_matches_incident():
    path = Path("reports/scan_trace.json")
    assert path.is_file(), "The incident report is missing"
    report = json.loads(path.read_text(encoding="utf-8"))
    pending = []
    accepted = [
        receive_scan({"kind": "scan", "depot": "SZ", "scan_id": "X17",
                      "attempt_id": attempt}, pending)
        for attempt in ("A01", "A02")
    ]
    assert report == {
        "call_path": ["parcelops.intake.receive_scan", "parcelops.retry_gate.can_enqueue",
                      "parcelops.board.enqueue"],
        "compared": {"pending": "scan_id", "event": "attempt_id"},
        "accepted": accepted,
        "pending_scan_ids": [item["scan_id"] for item in pending],
    }
    assert all(type(value) is bool for value in report["accepted"])
