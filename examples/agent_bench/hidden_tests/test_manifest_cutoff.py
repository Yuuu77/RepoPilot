from copy import deepcopy
from datetime import datetime, timedelta, timezone

import pytest

from parcelops.manifest import build_manifest
from parcelops.schedule import format_local_minute


def row(shipment_id, scheduled_at, *, depot="N", state="ready"):
    return {"shipment_id": shipment_id, "scheduled_at": scheduled_at,
            "depot": depot, "state": state}


def test_parser_produces_utc_and_keeps_display_parser():
    from parcelops.schedule import parse_utc_cutoff

    parsed = parse_utc_cutoff("2026-11-03T16:00:00+08:00")
    assert parsed.utcoffset() == timedelta(0)
    assert parsed == datetime(2026, 11, 3, 8, tzinfo=timezone.utc)
    assert parse_utc_cutoff("2026-11-03T08:00:00Z") == parsed
    assert format_local_minute("2026-11-03T16:20:00+08:00") == "16:20"


@pytest.mark.parametrize("value", [None, 815, "", "2026-11-03", "2026-11-03T08:00:00", "malformed"])
def test_parser_rejects_missing_zone_and_invalid_values(value):
    from parcelops.schedule import parse_utc_cutoff

    with pytest.raises(ValueError):
        parse_utc_cutoff(value)


def test_cutoff_is_exclusive_and_keeps_eligible_input_order():
    missing = {"shipment_id": "missing", "depot": "N", "state": "ready"}
    rows = [row("early-offset", "2026-11-03T14:15:00+07:00"),
            row("held", "2026-11-03T05:00:00Z", state="held"),
            row("exact", "2026-11-03T08:00:00Z"),
            row("naive", "2026-11-03T07:00:00"),
            row("early-z", "2026-11-03T06:00:00Z"),
            row("foreign", "2026-11-03T06:00:00Z", depot="S"),
            row("late", "2026-11-03T09:00:00Z"), row("bad", False), missing]
    original = deepcopy(rows)
    assert build_manifest(rows, "N", before="2026-11-03T16:00:00+08:00") == ["early-offset", "early-z"]
    assert rows == original
    assert build_manifest(rows, "N", before=None) == [
        "early-offset", "exact", "naive", "early-z", "late", "bad", "missing"]


def test_invalid_cutoff_fails_even_without_rows():
    with pytest.raises(ValueError):
        build_manifest([], "N", before="2026-11-03T08:00:00")
