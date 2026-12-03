from datetime import datetime, timezone
from pathlib import Path

import pytest

from inventory.contracts import Movement
from inventory.importer import load_movements

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


@pytest.mark.parametrize(
    "source, sample, reference, warehouse, delta, hour, minute",
    [
        ("sheets", "sheets.csv", "dock,42", "EAST-2", 12, 8, 30),
        ("scanners", "scanners.ndjson", "sorter-2-84", "NORTH-4", -2, 8, 45),
        ("carriers", "carriers.xml", "carrier-403", "SOUTH-1", 8, 9, 0),
    ],
)
def test_vendor_sample(source, sample, reference, warehouse, delta, hour, minute):
    payload = (SAMPLES / sample).read_text(encoding="utf-8")
    assert load_movements(source, payload) == (
        Movement(reference, "GO-543", warehouse, delta,
                 datetime(2026, 6, 12, hour, minute, tzinfo=timezone.utc)),
    )


@pytest.mark.parametrize("source", ["sheets", "scanners", "carriers"])
def test_empty_input(source):
    assert load_movements(source, "  \n") == ()
