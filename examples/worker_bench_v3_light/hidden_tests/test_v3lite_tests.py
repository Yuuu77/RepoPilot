import importlib
import importlib.util
import unittest
from pathlib import Path

import pytest


def run_candidate(name: str) -> unittest.TestResult:
    path = Path.cwd() / "tests" / f"test_{name}.py"
    spec = importlib.util.spec_from_file_location(f"_candidate_{name}", path)
    candidate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(candidate)
    suite = unittest.defaultTestLoader.loadTestsFromModule(candidate)
    result = suite.run(unittest.TestResult())
    assert result.testsRun > len(result.skipped), f"Supply executable {name} tests"
    return result


@pytest.mark.parametrize("name", ["fees", "pickups"])
def test_candidate_passes_unchanged_code(name):
    result = run_candidate(name)
    assert result.wasSuccessful(), result.failures + result.errors


@pytest.mark.parametrize(
    "name,original,replacement",
    [
        ("fees", "(items + 3) // 4", "items // 4"),
        ("pickups", "if ready and order_id not in seen:", "if ready:"),
    ],
    ids=["rounding", "duplicates"],
)
def test_candidate_detects_regression(name, original, replacement, monkeypatch):
    module = importlib.import_module(f"store.{name}")
    path = Path(module.__file__)
    source = path.read_text(encoding="utf-8")
    assert source.count(original) == 1
    namespace: dict = {}
    exec(compile(source.replace(original, replacement, 1), str(path), "exec"), namespace)
    function = "packing_fee_cents" if name == "fees" else "pickup_order_ids"
    monkeypatch.setattr(module, function, namespace[function])
    assert not run_candidate(name).wasSuccessful(), f"Tests missed regression in {name}"
