"""Regression tests for short atomic Patch staging paths in deep verified workspaces."""
from __future__ import annotations

from pathlib import Path

import pytest

from repopilot.core.models import FileChange, PatchSpec
from repopilot.core.permissions import Policy
from repopilot.tools import edit_tools


def _workspace(tmp_path: Path) -> Policy:
    # Matches verified edit mode: state/workspaces/<session>/<patch>/.
    # With long test roots on Windows, appending the target basename and a full
    # UUID to the staging file can exceed 260 characters.
    root = (tmp_path / "state" / "workspaces" / ("s" * 32) / ("p" * 64))
    root.mkdir(parents=True)
    return Policy(root)


def test_new_nested_file_uses_short_sibling_temp_and_cleans_up(tmp_path, monkeypatch):
    policy = _workspace(tmp_path)
    patch = edit_tools.proposal(policy, PatchSpec(
        rationale="Create test file", changes=[
            FileChange(path="tests/test_sort.py", content="def test_ok():\n    assert True\n")
        ]
    ))
    captured = []
    original_replace = edit_tools.os.replace

    def track_replace(source, destination):
        source, destination = Path(source), Path(destination)
        captured.append(source)
        assert source.parent == destination.parent
        assert source.name.startswith(".rp-")
        assert source.name.endswith(".tmp")
        assert len(source.name) <= 24
        return original_replace(source, destination)

    monkeypatch.setattr(edit_tools.os, "replace", track_replace)
    edit_tools.write_changes(policy, patch)

    assert len(captured) == 1
    assert policy.read("tests/test_sort.py") == "def test_ok():\n    assert True\n"
    assert not list(policy.root.rglob(".rp-*.tmp"))


def test_failed_replace_rolls_back_and_removes_short_staged_files(tmp_path, monkeypatch):
    policy = _workspace(tmp_path)
    existing = policy.root / "existing.py"
    existing.write_text("original = 1\n", encoding="utf-8")
    patch = edit_tools.proposal(policy, PatchSpec(
        rationale="Update two files", changes=[
            FileChange(path="existing.py", content="original = 2\n"),
            FileChange(path="tests/test_sort.py", content="def test_ok():\n    assert True\n"),
        ]
    ))
    def fail_replace(_source, _destination):
        raise OSError("simulated atomic rename failure")

    monkeypatch.setattr(edit_tools.os, "replace", fail_replace)
    with pytest.raises(OSError, match="atomic rename"):
        edit_tools.write_changes(policy, patch)

    assert existing.read_text(encoding="utf-8") == "original = 1\n"
    assert not (policy.root / "tests" / "test_sort.py").exists()
    assert not list(policy.root.rglob(".rp-*.tmp"))
