import json
from pathlib import Path

import pytest

from refunds import quote_refund
from shipping import quote_shipping


@pytest.mark.parametrize(
    "filename,call_path,expected_cases",
    [
        (
            "shipping.json",
            ["shipping.quote_shipping", "shipping.choose_service", "shipping.service_fee"],
            {
                "standard_boundary": quote_shipping(5000, False),
                "express_boundary": quote_shipping(5000, True),
            },
        ),
        (
            "refunds.json",
            ["refunds.quote_refund", "refunds.refund_percent"],
            {
                "within_window": quote_refund(2599, 14),
                "outside_window": quote_refund(2599, 15),
            },
        ),
    ],
    ids=["shipping", "refunds"],
)
def test_quote_report(filename, call_path, expected_cases):
    report_path = Path.cwd() / "reports" / filename
    assert report_path.is_file(), f"missing {report_path.name}"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    expected = {"call_path": call_path, "cases": expected_cases}
    assert json.dumps(report, sort_keys=True) == json.dumps(expected, sort_keys=True)
