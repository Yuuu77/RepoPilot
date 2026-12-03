import asyncio
import io
import json

import pytest
from rich.console import Console
from typer.testing import CliRunner

from repopilot.cli.commands import dispatch
from repopilot.cli.main import app
from repopilot.cli.renderer import Renderer
from repopilot.core.models import FileChange, PatchSpec
from repopilot.evaluation.runner import run_suite


def test_removed_mode_is_rejected_before_opening_session(runtime_factory):
    with pytest.raises(ValueError, match="Only single-agent"):
        runtime_factory(mode="multi")


@pytest.mark.parametrize("command", ["chat", "run"])
def test_cli_rejects_removed_mode(command, repo, tmp_path):
    args = [command] + (["explain"] if command == "run" else [])
    result = CliRunner().invoke(app, args + ["--repo", str(repo), "--mode", "multi",
                                          "--state-dir", str(tmp_path / "state")])
    assert result.exit_code == 2
    assert "--mode single" in result.output
    assert not (tmp_path / "state").exists()


def test_slash_mode_cannot_activate_removed_workflow(runtime_factory):
    runtime = runtime_factory()
    with pytest.raises(ValueError, match="/mode single"):
        asyncio.run(dispatch("/mode multi", runtime, Renderer(Console(file=io.StringIO()))))
    assert runtime.session.mode == "single"


def test_evaluation_defaults_to_single(tmp_path, monkeypatch):
    import repopilot.evaluation.runner as runner
    captured = {}

    async def evaluate(suite, output, settings, modes, *args):
        captured["modes"] = modes
        return {"summary": {"single": {}}}

    monkeypatch.setattr(runner, "run_suite", evaluate)
    suite = tmp_path / "suite.json"
    suite.write_text('{"tasks": []}')
    result = CliRunner().invoke(app, ["evaluate", "--suite", str(suite), "--output", str(tmp_path / "out")])
    assert result.exit_code == 0, result.output
    assert captured["modes"] == ["single"]


def test_invalid_evaluation_mode_creates_no_output(runtime_factory, tmp_path):
    runtime = runtime_factory()
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="Only single-agent"):
        asyncio.run(run_suite(tmp_path / "missing.json", output, runtime.settings,
                              ["multi"], False, False, "none"))
    assert not output.exists()


def test_previous_single_session_preserves_pending_approval(runtime_factory):
    runtime = runtime_factory()
    patch = runtime.propose(PatchSpec(rationale="fix sum", changes=[
        FileChange(path="app.py", content="def add(a, b):\n    return a + b\n")]))
    data = runtime.session.model_dump()
    data["task"].update(stage="supervisor", plan=None, diagnosis=None, review=None)
    with runtime.store.db:
        runtime.store.db.execute("UPDATE sessions SET data=? WHERE id=?",
                                 (json.dumps(data), runtime.session.session_id))
    runtime.resume_session(runtime.session.session_id)
    result = asyncio.run(runtime.run("", resume=True))
    assert result.status == "approval_required" and result.patch_id == patch.patch_id
    assert runtime.session.task.stage == "coding"
    assert not runtime.provider.requests
    asyncio.run(runtime.approve(patch.patch_id))
    assert runtime.session.task.status == "applied"
    assert "return a - b" in runtime.policy.read("app.py")


def test_previous_multi_session_is_retained_without_execution(runtime_factory):
    runtime = runtime_factory()
    data = runtime.session.model_dump()
    data["mode"] = "multi"
    original = json.dumps(data)
    with runtime.store.db:
        runtime.store.db.execute("UPDATE sessions SET data=? WHERE id=?", (original, runtime.session.session_id))
    with pytest.raises(ValueError, match="start a new single-agent session"):
        runtime.store.load(runtime.session.session_id)
    assert runtime.store.db.execute("SELECT data FROM sessions WHERE id=?", (runtime.session.session_id,)).fetchone()[0] == original
    assert not runtime.provider.requests
