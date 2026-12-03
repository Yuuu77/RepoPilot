"""Direct Patch flow: y/n review, adaptive Diff, durable and conflict-safe undo."""
from __future__ import annotations

import asyncio
import io
from pathlib import Path

import pytest
from rich.console import Console

from repopilot.cli.commands import dispatch
from repopilot.cli.diff_view import file_diffs, render_diff
from repopilot.cli.renderer import Renderer
from repopilot.cli.repl import approval_reply_command, pending_patch
from repopilot.config import Settings
from repopilot.core.models import FileChange, PatchSpec, TaskState
from repopilot.core.runtime import Runtime
from conftest import ScriptedProvider


def patch_for(runtime, *changes):
    return runtime.propose(PatchSpec(rationale="Apply a checked change", changes=[
        FileChange(path=name, content=content) for name, content in changes]))


def test_direct_approval_writes_without_pytest_then_undo(runtime_factory):
    runtime = runtime_factory(edit_mode="direct")
    patch = patch_for(runtime, ("new.txt", "Hello\n"))
    assert pending_patch(runtime) is not None
    assert approval_reply_command("y", runtime) == "/approve " + patch.patch_id
    assert not (runtime.policy.root / "new.txt").exists()
    response = asyncio.run(runtime.approve(patch.patch_id))
    assert response["status"] == "completed"
    assert (runtime.policy.root / "new.txt").read_text() == "Hello\n"
    assert runtime.session.task.test is None
    assert runtime.session.task.workspace is None
    assert runtime.checkpoints()[0]["state"] == "applied"
    assert asyncio.run(runtime.approve(patch.patch_id))["already_applied"]
    undone = runtime.undo()
    assert undone["files"] == ["new.txt"]
    assert not (runtime.policy.root / "new.txt").exists()
    assert runtime.checkpoints()[0]["state"] == "undone"
    assert runtime.session.task.status == "undone"


def test_direct_reject_y_n_is_not_a_new_llm_task(runtime_factory):
    runtime = runtime_factory(edit_mode="direct")
    patch = patch_for(runtime, ("new.txt", "Hello"))
    assert approval_reply_command("n", runtime) == "/reject " + patch.patch_id
    assert approval_reply_command("d", runtime) == "/diff --full"
    assert approval_reply_command("f", runtime) == "/diff --stat"
    runtime.reject(patch.patch_id)
    assert approval_reply_command("y", runtime) is None
    assert not (runtime.policy.root / "new.txt").exists()
    with pytest.raises(ValueError, match="No applied"):
        runtime.undo()


def test_multifile_create_delete_edit_undo_is_all_or_nothing(runtime_factory):
    runtime = runtime_factory(edit_mode="direct")
    repo = runtime.policy.root
    (repo / "old.txt").write_bytes(b"old file\n")
    patch = patch_for(runtime, ("app.py", "def add(a, b):\n    return a + b\n"),
                      ("old.txt", None), ("created.txt", "created"))
    asyncio.run(runtime.approve(patch.patch_id))
    assert (repo / "created.txt").read_text() == "created"
    assert not (repo / "old.txt").exists()
    assert "a + b" in (repo / "app.py").read_text()
    result = runtime.undo()
    assert len(result["files"]) == 3
    assert not (repo / "created.txt").exists()
    assert (repo / "old.txt").read_bytes() == b"old file\n"
    assert "a - b" in (repo / "app.py").read_text()


def test_external_edit_blocks_entire_undo_without_overwriting(runtime_factory):
    runtime = runtime_factory(edit_mode="direct")
    repo = runtime.policy.root
    patch = patch_for(runtime, ("app.py", "changed\n"), ("z.txt", "agent\n"))
    asyncio.run(runtime.approve(patch.patch_id))
    (repo / "z.txt").write_text("user's VS Code edit\n")
    with pytest.raises(PermissionError, match="has changed"):
        runtime.undo()
    assert (repo / "app.py").read_text() == "changed\n"
    assert (repo / "z.txt").read_text() == "user's VS Code edit\n"
    assert runtime.checkpoints()[0]["state"] == "applied"


def test_original_edit_before_approval_is_rejected_without_checkpoint(runtime_factory):
    runtime = runtime_factory(edit_mode="direct")
    patch = patch_for(runtime, ("app.py", "changed"))
    runtime.policy.path("app.py").write_text("user change")
    with pytest.raises(PermissionError, match="changed"):
        asyncio.run(runtime.approve(patch.patch_id))
    assert runtime.checkpoints() == []


def test_resume_session_keeps_undo_blobs(runtime_factory, repo, tmp_path):
    runtime = runtime_factory(edit_mode="direct")
    patch = patch_for(runtime, ("new.txt", "survive restart\n"))
    asyncio.run(runtime.approve(patch.patch_id))
    sid = runtime.session.session_id
    settings = runtime.settings.model_copy(deep=True)
    asyncio.run(runtime.close())
    resumed = Runtime(repo, settings, session_id=sid, provider=ScriptedProvider([]))
    assert resumed.session.edit_mode == "direct"
    assert resumed.checkpoints()[0]["state"] == "applied"
    result = resumed.undo()
    assert result["status"] == "undone"
    assert not (repo / "new.txt").exists()
    asyncio.run(resumed.close())


def test_consecutive_undo_stack_uses_checkpoint_history(runtime_factory):
    runtime = runtime_factory(edit_mode="direct")
    repo = runtime.policy.root
    first = patch_for(runtime, ("first.txt", "first"))
    asyncio.run(runtime.approve(first.patch_id))
    runtime.session.task = TaskState(goal="second")
    second = patch_for(runtime, ("second.txt", "second"))
    asyncio.run(runtime.approve(second.patch_id))
    runtime.undo()
    assert not (repo / "second.txt").exists()
    assert (repo / "first.txt").exists()
    runtime.undo()
    assert not (repo / "first.txt").exists()
    with pytest.raises(ValueError, match="No applied"):
        runtime.undo()


def test_pending_proposal_blocks_undo(runtime_factory):
    runtime = runtime_factory(edit_mode="direct")
    first = patch_for(runtime, ("new.txt", "x"))
    asyncio.run(runtime.approve(first.patch_id))
    runtime.session.task = TaskState(goal="again")
    patch_for(runtime, ("later.txt", "y"))
    with pytest.raises(PermissionError, match="pending Patch"):
        runtime.undo()


def test_checkpoint_count_retention_is_enforced(runtime_factory):
    runtime = runtime_factory(edit_mode="direct")
    runtime.settings.checkpoint_max_per_session = 2
    for i in range(3):
        runtime.session.task = TaskState(goal=f"create {i}")
        patch = patch_for(runtime, (f"file{i}.txt", str(i)))
        asyncio.run(runtime.approve(patch.patch_id))
    assert len(runtime.checkpoints()) == 2


def test_diff_view_shows_statistics_and_adaptive_preview(runtime_factory):
    runtime = runtime_factory(edit_mode="direct")
    patch = patch_for(runtime, ("app.py", "def add(a, b):\n    return a + b\n"),
                      ("new.txt", "one\ntwo\n"))
    files = file_diffs(patch)
    assert len(files) == 2
    assert files[0].kind == "modify" and files[1].kind == "create"
    assert files[1].added == 2
    out = io.StringIO()
    console = Console(file=out, force_terminal=False, width=120)
    render_diff(console, patch, mode="stat")
    assert "app.py" in out.getvalue() and "new.txt" in out.getvalue()
    assert "@@" not in out.getvalue()
    out = io.StringIO()
    console = Console(file=out, force_terminal=False, width=120)
    render_diff(console, patch, mode="full", path="app.py")
    assert "+    return a + b" in out.getvalue()
    assert "+++ b/new.txt" not in out.getvalue()


def test_large_diff_collapses_automatically(runtime_factory):
    runtime = runtime_factory(edit_mode="direct")
    patch = patch_for(runtime, ("large.txt", "\n".join(f"line-{i}" for i in range(300))))
    out = io.StringIO()
    render_diff(Console(file=out, force_terminal=False), patch)
    text = out.getvalue()
    # Summary-only UI no longer prints a "Large patch" banner or full Diff.
    assert "Created large.txt" in text
    assert "+300" in text
    assert "line-299" not in text
    assert "@@" not in text


def test_dispatch_diff_and_undo_are_real_cli_operations(runtime_factory):
    runtime = runtime_factory(edit_mode="direct")
    patch = patch_for(runtime, ("test.txt", "Hello"))
    out = io.StringIO()
    renderer = Renderer(Console(file=out, force_terminal=False))
    asyncio.run(dispatch("/diff --stat", runtime, renderer))
    asyncio.run(dispatch("/approve " + patch.patch_id, runtime, renderer))
    assert (runtime.policy.root / "test.txt").exists()
    asyncio.run(dispatch("/checkpoints", runtime, renderer))
    asyncio.run(dispatch("/undo", runtime, renderer))
    assert not (runtime.policy.root / "test.txt").exists()
    assert "Restored" in out.getvalue()


def test_direct_commit_is_explicitly_unnecessary(runtime_factory):
    runtime = runtime_factory(edit_mode="direct")
    patch = patch_for(runtime, ("test.txt", "Hello"))
    asyncio.run(runtime.approve(patch.patch_id))
    with pytest.raises(ValueError, match="unnecessary"):
        runtime.commit(patch.patch_id)


def test_edit_mode_defaults_to_direct_but_old_sessions_remain_verified(tmp_path):
    settings = Settings(state_dir=tmp_path / "state", model="test")
    assert settings.edit_mode == "direct"
    from repopilot.core.models import Session
    old = Session.model_validate({"repo": str(tmp_path), "model": "test"})
    assert old.edit_mode == "verified"

class _QuietInput:
    from contextlib import nullcontext
    def raw_mode(self):
        return self.nullcontext()
    def attach(self, callback):
        return self.nullcontext()


class _ScriptedPrompt:
    def __init__(self, *inputs):
        self.inputs = iter(inputs)
        self.labels = []
        self.input = _QuietInput()
    async def prompt_async(self, label):
        self.labels.append(label)
        return next(self.inputs)


def test_repl_y_uses_exact_patch_and_applies_direct(runtime_factory):
    from repopilot.cli.repl import repl
    runtime = runtime_factory(edit_mode="direct")
    patch_for(runtime, ("interaction.txt", "from prompt"))
    prompt = _ScriptedPrompt("y", "/exit")
    asyncio.run(repl(runtime, Renderer(Console(file=io.StringIO())), prompt))
    assert "Apply proposed Patch? [y/n/d/f]" in prompt.labels[0]
    assert (runtime.policy.root / "interaction.txt").read_text() == "from prompt"


def test_repl_n_rejects_without_writing(runtime_factory):
    from repopilot.cli.repl import repl
    runtime = runtime_factory(edit_mode="direct")
    patch_for(runtime, ("interaction.txt", "not written"))
    prompt = _ScriptedPrompt("n", "/exit")
    asyncio.run(repl(runtime, Renderer(Console(file=io.StringIO())), prompt))
    assert not (runtime.policy.root / "interaction.txt").exists()


def test_y_n_refuse_simultaneous_shell_and_patch_approvals(runtime_factory):
    from repopilot.core.models import ShellRequest
    runtime = runtime_factory(edit_mode="direct")
    patch_for(runtime, ("interaction.txt", "x"))
    req = ShellRequest(request_id="sha256-request", arguments={"command":"rm file"},
                       cwd=str(runtime.policy.root), repo=str(runtime.policy.root),
                       shell="bash", session_id=runtime.session.session_id,
                       policy_version="shell-gates-3", reasons=["unknown"])
    runtime.session.shell_requests[req.request_id] = req
    with pytest.raises(ValueError, match="Both Bash and Patch"):
        approval_reply_command("y", runtime)
    assert not (runtime.policy.root / "interaction.txt").exists()


def test_multifile_checkpoint_restores_permissions(runtime_factory):
    import os
    import stat
    runtime = runtime_factory(edit_mode="direct")
    target = runtime.policy.root / "app.py"
    os.chmod(target, 0o640)
    before_mode = stat.S_IMODE(target.stat().st_mode)
    patch = patch_for(runtime, ("app.py", "changed"))
    asyncio.run(runtime.approve(patch.patch_id))
    assert stat.S_IMODE(target.stat().st_mode) == before_mode
    runtime.undo()
    assert stat.S_IMODE(target.stat().st_mode) == before_mode


def test_read_only_permission_blocks_direct_write(runtime_factory):
    runtime = runtime_factory(edit_mode="direct", permission="read-only")
    with pytest.raises(PermissionError):
        patch_for(runtime, ("test.txt", "do not write"))
    assert not (runtime.policy.root / "test.txt").exists()


def test_interrupted_apply_cannot_replay_side_effects(runtime_factory, monkeypatch):
    import repopilot.core.runtime as runtime_module
    runtime = runtime_factory(edit_mode="direct")
    patch = patch_for(runtime, ("new.txt", "should never be created"))
    def interrupted(*args):
        raise OSError("simulated disk failure")
    monkeypatch.setattr(runtime_module, "write_changes", interrupted)
    with pytest.raises(OSError, match="disk failure"):
        asyncio.run(runtime.approve(patch.patch_id))
    assert runtime.session.task.status == "applying"
    assert runtime.checkpoints()[0]["state"] == "applying"
    with pytest.raises(PermissionError, match="interrupted"):
        asyncio.run(runtime.approve(patch.patch_id))
    assert not (runtime.policy.root / "new.txt").exists()


def test_undo_conflict_when_symlink_replaces_agent_created_file(runtime_factory, tmp_path):
    runtime = runtime_factory(edit_mode="direct")
    patch = patch_for(runtime, ("created.txt", "Agent wrote this"))
    asyncio.run(runtime.approve(patch.patch_id))
    created = runtime.policy.root / "created.txt"
    created.unlink()
    outside = tmp_path / "outside.txt"
    outside.write_text("private")
    try:
        created.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("Creating symlinks requires extra permissions on this platform")
    with pytest.raises(PermissionError, match="no longer an accessible"):
        runtime.undo()
    assert outside.read_text() == "private"
