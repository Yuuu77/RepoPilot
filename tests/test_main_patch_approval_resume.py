"""Main Agent multi-step Patches continue after approval using persisted Todo state."""
from __future__ import annotations

import asyncio
import io
import json

from rich.console import Console

from conftest import ScriptedProvider
from repopilot.cli.commands import dispatch
from repopilot.cli.renderer import Renderer
from repopilot.core.models import ModelReply, TestResult as RunTestResult, ToolCall
from repopilot.core.runtime import Runtime


def call(call_id: str, tool: str, **kwargs) -> ModelReply:
    return ModelReply(
        calls=[ToolCall(id=call_id, name=tool, arguments=json.dumps(kwargs))],
        tokens=10,
    )


def plan_then_patch():
    return [
        call("plan", "todo_write", todos=[
            {"content": "Create pytest coverage", "status": "in_progress"},
            {"content": "Run pytest and report results", "status": "pending"},
        ]),
        call("write-tests", "write_file", path="tests/test_sort.py",
             content="def test_sorted():\n    assert sorted([2, 1]) == [1, 2]\n",
             rationale="Add automated test"),
    ]


def test_main_patch_with_pending_todo_resumes_and_runs_tests(runtime_factory, monkeypatch, repo):
    from repopilot.core import runtime as runtime_module
    ran = []

    async def fake_run_tests(policy):
        ran.append(str(policy.root))
        return RunTestResult(success=True, exit_code=0, stdout="1 passed", stderr="",
                             duration=0.01, workspace=str(policy.root))

    monkeypatch.setattr(runtime_module, "run_tests", fake_run_tests)
    rt = None

    async def advance_todo(_, __, ___):
        # IDs are harness-generated and must be observed, never invented.
        return call("complete-writing", "todo_update", id=rt.session.task.todos[0].id,
                    action="complete")

    async def start_tests(_, __, ___):
        return call("claim-tests", "todo_update", id=rt.session.task.todos[1].id,
                    action="claim")

    async def finish_tests(_, __, ___):
        return call("complete-tests", "todo_update", id=rt.session.task.todos[1].id,
                    action="complete")

    rt = runtime_factory(plan_then_patch() + [
        advance_todo,
        start_tests,
        call("pytest", "run_tests"),
        finish_tests,
        ModelReply(text="Pytest executed successfully: 1 passed.", tokens=10),
    ], edit_mode="direct", trust_tests=True)

    result = asyncio.run(rt.run("Create tests, get approval, then run pytest and report"))
    assert result.status == "approval_required"
    assert rt.session.task.auto_continue_approvals is True
    assert rt.session.task.resume_after_patch_approval is True
    assert not (repo / "tests/test_sort.py").exists()
    patch_id = rt.session.task.patch.patch_id

    ui = Renderer(Console(file=io.StringIO(), force_terminal=False))
    assert asyncio.run(dispatch("/approve " + patch_id, rt, ui))
    assert rt.session.task.status == "completed"
    assert len(ran) == 1
    assert rt.session.task.test is not None and rt.session.task.test.success
    assert [t.status for t in rt.session.task.todos] == ["completed", "completed"]
    assert (repo / "tests/test_sort.py").is_file()
    assert "1 passed" in rt.session.task.summary
    assert len(rt.checkpoints()) == 1
    assert asyncio.run(rt.approve(patch_id))["already_applied"] is True
    assert len(rt.checkpoints()) == 1


def test_direct_one_step_patch_still_ends_on_approval(runtime_factory):
    rt = runtime_factory([
        call("write", "write_file", path="one.py", content="x = 1\n",
             rationale="Simple one-step edit"),
    ], edit_mode="direct")
    assert asyncio.run(rt.run("Create one.py only")).status == "approval_required"
    approval = asyncio.run(rt.approve(rt.session.task.patch.patch_id))
    assert approval["status"] == "completed"
    assert len(rt.provider.requests) == 1
    assert not rt.session.task.resume_after_patch_approval


def test_single_in_progress_todo_without_followup_does_not_auto_resume(runtime_factory):
    rt = runtime_factory([
        call("plan", "todo_write", todos=[
            {"content": "Create file", "status": "in_progress"},
        ]),
        call("write", "write_file", path="one.py", content="x = 2\n",
             rationale="Simple one-step edit"),
    ], edit_mode="direct")
    assert asyncio.run(rt.run("Only create one.py")).status == "approval_required"
    assert not rt.session.task.resume_after_patch_approval
    assert asyncio.run(rt.approve(rt.session.task.patch.patch_id))["status"] == "completed"
    assert len(rt.provider.requests) == 2


def test_unapproved_main_patch_never_executes_followup(runtime_factory, repo):
    rt = runtime_factory(plan_then_patch(), edit_mode="direct")
    assert asyncio.run(rt.run("Create tests and then run pytest")).status == "approval_required"
    patch_id = rt.session.task.patch.patch_id
    rt.reject(patch_id)
    assert rt.session.task.status == "rejected"
    assert not (repo / "tests/test_sort.py").exists()
    assert len(rt.provider.requests) == 2
    assert not rt.checkpoints()


def test_interrupted_main_patch_approval_survives_session_reload(runtime_factory, repo):
    rt = runtime_factory(plan_then_patch(), edit_mode="direct")
    goal = "Create tests and then run pytest"
    assert asyncio.run(rt.run(goal)).status == "approval_required"
    patch_id = rt.session.task.patch.patch_id
    approval = asyncio.run(rt.approve(patch_id))
    assert approval["status"] == "paused"
    assert rt.session.task.resume_after_patch_approval
    sid, settings = rt.session.session_id, rt.settings.model_copy(deep=True)
    asyncio.run(rt.close())
    # A resumed Agent can continue the existing task without replaying the Patch.
    restored = Runtime(repo, settings, session_id=sid, provider=ScriptedProvider([
        ModelReply(text="Patch applied; pytest has not been run.", tokens=10),
    ]))
    try:
        result = asyncio.run(restored.run(goal, resume=True))
        # Unfinished Todo means it does not fabricate task success.
        assert result.status == "paused"
        assert "Unfinished TodoWrite" in result.text
        assert restored.session.task.approved_hash == patch_id
        assert not restored.session.task.resume_after_patch_approval
        assert len(restored.checkpoints()) == 1
        assert (repo / "tests/test_sort.py").is_file()
    finally:
        asyncio.run(restored.close())


def test_main_pending_todo_verified_edit_mode_remains_manual(runtime_factory, repo):
    rt = runtime_factory(plan_then_patch(), edit_mode="verified")
    assert asyncio.run(rt.run("Create tests and then run pytest")).status == "approval_required"
    patch_id = rt.session.task.patch.patch_id
    approval = asyncio.run(rt.approve(patch_id))
    assert approval["status"] == "applied"
    assert rt.session.task.status == "applied"
    assert len(rt.provider.requests) == 2
    assert not (repo / "tests/test_sort.py").exists()
    assert not rt.session.task.resume_after_patch_approval

class _QuietInput:
    from contextlib import nullcontext

    def raw_mode(self):
        return self.nullcontext()

    def attach(self, callback):
        return self.nullcontext()


class _ScriptedPrompt:
    def __init__(self, *lines):
        self.lines = iter(lines)
        self.input = _QuietInput()

    async def prompt_async(self, label):
        return next(self.lines)


def test_repl_y_approval_resumes_main_direct_multistep_patch(runtime_factory, repo):
    from repopilot.cli.repl import repl

    rt = runtime_factory(plan_then_patch() + [
        ModelReply(text="I still need to run pytest.", tokens=10),
    ], edit_mode="direct")
    assert asyncio.run(rt.run("Create tests, then run pytest after approval")).status == "approval_required"
    prompt = _ScriptedPrompt("y", "/exit")
    asyncio.run(repl(rt, Renderer(Console(file=io.StringIO(), force_terminal=False)), prompt))
    assert (repo / "tests/test_sort.py").is_file()
    assert rt.session.task.checkpoint_id is not None  # repl has closed the SQLite store
    # The Main Agent was actually resumed, but an unfinished Todo correctly
    # prevents treating a narrative as verified test execution.
    assert len(rt.provider.requests) == 3
    assert rt.session.task.status == "paused"
    assert "Unfinished TodoWrite" in rt.session.task.summary
