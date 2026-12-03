import json
from pathlib import Path

import pytest

from ops_portal.gateway import replay


REPORTS = {
    "delivery": {
        "service": "make_quote",
        "rule": "choose_service",
        "configuration": {
            "path": "config/carrier_schedules.json",
            "loader": "ops_portal.delivery.policy.read_schedule",
            "default_profile": "retail",
            "override_layers": ["channels", "territories"],
        },
    },
    "refunds": {
        "service": "preview_return",
        "rule": "decide_return",
        "configuration": {
            "path": "config/return_matrix.json",
            "loader": "ops_portal.refunds.policy.get_policy",
            "default_profile": "store",
            "override_layers": ["sale_kinds", "customer_segments"],
        },
    },
    "replenishment": {
        "service": "build_recommendation",
        "rule": "plan_order",
        "configuration": {
            "path": "config/inventory_profiles.json",
            "loader": "ops_portal.replenishment.policy.load_limits",
            "default_profile": "daily",
            "override_layers": ["cadences", "sites"],
        },
    },
}


@pytest.mark.parametrize("workflow, expected", REPORTS.items(), ids=REPORTS.keys())
def test_trace_report(workflow, expected):
    path = Path(f"reports/{workflow}.json")
    assert path.is_file(), f"missing report {path.as_posix()}"
    report = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(report, dict)
    assert set(report) == {"call_path", "configuration", "cases"}
    assert report["call_path"] == [
        "ops_portal.gateway.replay",
        f"ops_portal.{workflow}.endpoint.handle",
        f"ops_portal.{workflow}.service.{expected['service']}",
        f"ops_portal.{workflow}.rules.{expected['rule']}",
    ]
    assert report["configuration"] == expected["configuration"]

    scenarios_path = Path(f"scenarios/{workflow}.json")
    scenarios = json.loads(scenarios_path.read_text(encoding="utf-8"))
    assert isinstance(report["cases"], dict)
    assert set(report["cases"]) == {scenario["id"] for scenario in scenarios}
    for scenario in scenarios:
        actual = report["cases"][scenario["id"]]
        result = replay(scenario["operation"], scenario["payload"])
        # Canonical JSON keeps booleans distinct from integers and integers
        # distinct from floats while allowing any object-key ordering.
        assert json.dumps(actual, sort_keys=True) == json.dumps(result, sort_keys=True), scenario["id"]
