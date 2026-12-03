import importlib
import importlib.util
import sys
import types
import unittest
from pathlib import Path

import pytest


def run_candidate(name: str) -> unittest.TestResult:
    path = Path.cwd() / "tests" / f"test_{name}.py"
    spec = importlib.util.spec_from_file_location(f"_candidate_{name}", path)
    client = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(client)
    suite = unittest.defaultTestLoader.loadTestsFromModule(client)
    result = suite.run(unittest.TestResult())
    assert result.testsRun > len(result.skipped), f"Supply executable {name} tests"
    return result


@pytest.mark.parametrize("name", ["allocation", "replenishment", "ledger"])
def test_candidate_passes_unchanged_code(name):
    result = run_candidate(name)
    assert result.wasSuccessful(), result.failures + result.errors


@pytest.mark.parametrize(
    "name,original,replacement",
    [
        ("allocation", "if not lot.quarantined:", "if True:"),
        ("allocation", "lot.on_hand - lot.reserved", "lot.on_hand"),
        ("allocation", "key=lambda lot: lot.priority", "key=lambda lot: (lot.priority, lot.code)"),
        ("replenishment", "level.on_hand + level.incoming", "level.on_hand"),
        ("replenishment", "projected <= level.reorder_at", "projected < level.reorder_at"),
        ("replenishment", "(needed + level.case_size - 1) // level.case_size", "needed // level.case_size"),
        ("ledger", "            continue\n", ""),
        ("ledger", "if previous != event:", "if False:"),
        ("ledger", "if balance < 0:", "if False:"),
    ],
    ids=["quarantine", "reserved-stock", "stable-ties", "incoming", "threshold",
         "full-cases", "duplicate", "conflicting-duplicate", "negative-balance"],
)
def test_candidate_detects_changed_behavior(name, original, replacement, monkeypatch):
    qualified = f"warehouse.{name}"
    module = importlib.import_module(qualified)
    path = Path(module.__file__)
    text = path.read_text(encoding="utf-8")
    assert text.count(original) == 1
    mutant = types.ModuleType(qualified)
    mutant.__file__ = module.__file__
    mutant.__package__ = module.__package__
    monkeypatch.setitem(sys.modules, qualified, mutant)
    monkeypatch.setattr(sys.modules["warehouse"], name, mutant)
    exec(compile(text.replace(original, replacement, 1), str(path), "exec"), mutant.__dict__)
    assert not run_candidate(name).wasSuccessful(), f"Suite missed change in {name}"
