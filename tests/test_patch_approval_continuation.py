"""Human Patch approval resumes a delegated coding workflow without replaying edits."""
from __future__ import annotations

import asyncio
import io
import json

from rich.console import Console

from conftest import ScriptedProvider, submit_worker_changes
from repopilot.cli.commands import dispatch
from repopilot.cli.renderer import Renderer
from repopilot.core.models import ModelReply, TestResult as RunTestResult, ToolCall
from repopilot.core.runtime import Runtime


def tool_call(call_id: str, name: str, **arguments) -> ModelReply:
    return ModelReply(calls=[ToolCall(id=call_id, name=name,
                                      arguments=json.dumps(arguments))], tokens=10)


def delegated_file_responses(*continuation):
    async def combine_worker_patch(messages, _tools, _delta):
        return tool_call("combine", "propose_worker_patches",
                          worker_ids=[worker_id_from_batch(messages)])

    return [
        tool_call("delegated-task", "task", tasks=[
            {"label": "Create sort helper", "prompt": "Create src/quicksort.py",
             "write_files": ["src/quicksort.py"]},
        ]),
        submit_worker_changes(tool_call(
            "worker-write", "write_file", path="src/quicksort.py",
            content="def quicksort(seq):\n    return sorted(seq)\n", rationale="Implement quicksort",
        )),
        combine_worker_patch,
        *continuation,
    ]


def worker_id_from_batch(messages):
    result = next(m for m in messages if m.get("tool_call_id") == "delegated-task")
    batch = json.loads(result["content"])["data"]
    return batch["workers"][0]["worker_id"]


def render():
    return Renderer(Console(file=io.StringIO(), force_terminal=False))


def apply(rt):
    return asyncio.run(dispatch("/approve " + rt.session.task.patch.patch_id, rt, render()))


def test_delegated_patch_approval_auto_resumes_parent_and_reads_applied_file(runtime_factory, repo):
    rt = runtime_factory(delegated_file_responses(
        tool_call("verify-file", "read_file", path="src/quicksort.py", start_line=1, end_line=2),
        ModelReply(text="Main Agent inspected the approved file. Tests were not run.", tokens=10),
    ), edit_mode="direct")
    result = asyncio.run(rt.run("Have task create src/quicksort.py; after approval main verifies it"))
    assert result.status == "approval_required"
    assert rt.session.task.resume_after_patch_approval
    assert not (repo / "src/quicksort.py").exists()
    patch_id = rt.session.task.patch.patch_id
    assert apply(rt) is True
    assert (repo / "src/quicksort.py").is_file()
    assert rt.session.task.status == "completed"
    assert "Main Agent inspected" in rt.session.task.summary
    assert rt.session.task.approved_hash == patch_id
    assert not rt.session.task.resume_after_patch_approval
    assert rt.session.task.read_progress["src/quicksort.py"].ranges == [[1, 2]]
    assert len(rt.checkpoints()) == 1
    assert len(rt.provider.requests) == 5
    # Approval continues the Coding Agent with the existing Worker result.
    resume_req, tools = rt.provider.requests[3]
    assert "task" in {tool["function"]["name"] for tool in tools}
    assert any("human approved and applied" in str(m.get("content", ""))
               for m in resume_req)
    assert any("original" in str(m.get("content", "")).lower()
               for m in resume_req)
    # Re-running the exact approval is idempotent and never replays the edit.
    assert asyncio.run(rt.approve(patch_id))["already_applied"]
    assert len(rt.checkpoints()) == 1


def test_direct_non_delegated_approval_does_not_resume_model(runtime_factory):
    rt = runtime_factory([tool_call("write", "write_file", path="regular.py",
                                   content="x = 1\n", rationale="regular edit")],
                         edit_mode="direct")
    assert asyncio.run(rt.run("Create regular.py")).status == "approval_required"
    apply(rt)
    assert rt.session.task.status == "completed"
    assert len(rt.provider.requests) == 1
    assert not rt.session.task.resume_after_patch_approval


def test_rejected_delegated_patch_never_resumes_or_writes(runtime_factory, repo):
    rt = runtime_factory(delegated_file_responses(), edit_mode="direct")
    assert asyncio.run(rt.run("Delegate file creation")).status == "approval_required"
    patch_id = rt.session.task.patch.patch_id
    asyncio.run(dispatch("/reject " + patch_id, rt, render()))
    assert rt.session.task.status == "rejected"
    assert not rt.session.task.resume_after_patch_approval
    assert not (repo / "src/quicksort.py").exists()
    assert len(rt.provider.requests) == 3
    assert rt.checkpoints() == []


def test_interrupted_after_approval_can_continue_without_reapplying(runtime_factory, repo):
    rt = runtime_factory(delegated_file_responses(), edit_mode="direct")
    goal = "Delegate creation, then have Main inspect it"
    assert asyncio.run(rt.run(goal)).status == "approval_required"
    patch = rt.session.task.patch
    approval = asyncio.run(rt.approve(patch.patch_id))
    assert approval["status"] == "paused"
    assert rt.session.task.resume_after_patch_approval
    assert len(rt.checkpoints()) == 1
    sid, settings = rt.session.session_id, rt.settings.model_copy(deep=True)
    asyncio.run(rt.close())
    restored = Runtime(repo, settings, session_id=sid, provider=ScriptedProvider([
        tool_call("recheck", "read_file", path="src/quicksort.py", start_line=1, end_line=2),
        ModelReply(text="Main inspected the applied file."),
    ]))
    try:
        result = asyncio.run(restored.run(goal, resume=True))
        assert result.status == "completed"
        assert restored.session.task.approved_hash == patch.patch_id
        assert len(restored.checkpoints()) == 1
        assert (repo / "src/quicksort.py").read_text().startswith("def quicksort")
    finally:
        asyncio.run(restored.close())


def test_after_approval_main_can_run_authorized_tests(runtime_factory, monkeypatch):
    import repopilot.core.runtime as runtime_module
    called = []

    async def mock_tests(policy):
        called.append(policy.root)
        return RunTestResult(success=True, exit_code=0, stdout="2 passed", stderr="",
                          duration=0.01, workspace=str(policy.root))

    monkeypatch.setattr(runtime_module, "run_tests", mock_tests)
    rt = runtime_factory(delegated_file_responses(
        tool_call("verify", "run_tests"),
        ModelReply(text="Verified: two tests passed."),
    ), edit_mode="direct", trust_tests=True)
    assert asyncio.run(rt.run("Task writes then Main runs tests")).status == "approval_required"
    apply(rt)
    assert len(called) == 1
    assert rt.session.task.test.success is True
    assert rt.session.task.status == "completed"
    assert "two tests passed" in rt.session.task.summary


def test_failed_tests_remain_failed_even_if_main_summarizes(runtime_factory, monkeypatch):
    import repopilot.core.runtime as runtime_module

    async def bad_tests(policy):
        return RunTestResult(success=False, exit_code=1, stdout="", stderr="1 failed",
                          duration=0.01, workspace=str(policy.root))

    monkeypatch.setattr(runtime_module, "run_tests", bad_tests)
    rt = runtime_factory(delegated_file_responses(
        tool_call("verify", "run_tests"),
        ModelReply(text="Tests failed; user must review before further edits."),
    ), edit_mode="direct", trust_tests=True)
    assert asyncio.run(rt.run("Task writes then Main runs tests")).status == "approval_required"
    apply(rt)
    assert rt.session.task.status == "verification_failed"
    assert not rt.session.task.test.success
    assert len(rt.checkpoints()) == 1


def test_failure_to_run_tests_with_untrusted_repo_is_not_a_false_test_pass(runtime_factory):
    rt = runtime_factory(delegated_file_responses(
        tool_call("verify", "run_tests"),
        ModelReply(text="Automated tests not executed: --trust-tests is required."),
    ), edit_mode="direct", trust_tests=False)
    assert asyncio.run(rt.run("Main validates if authorized")).status == "approval_required"
    apply(rt)
    assert rt.session.task.test is None
    assert "not executed" in rt.session.task.summary


def test_new_patch_from_main_requires_second_human_approval(runtime_factory, repo):
    rt = runtime_factory(delegated_file_responses(
        tool_call("fix-after-check", "write_file", path="src/quicksort.py",
                  content="def quicksort(seq):\n    return list(sorted(seq))\n",
                  rationale="Fix from verification"),
        tool_call("inspect-revision", "read_file", path="src/quicksort.py", start_line=1, end_line=2),
        ModelReply(text="Main checked approved revision."),
    ), edit_mode="direct")
    assert asyncio.run(rt.run("Delegate code then verify; fix it if needed")).status == "approval_required"
    first = rt.session.task.patch.patch_id
    apply(rt)
    assert rt.session.task.status == "approval_required"
    assert rt.session.task.patch.patch_id != first
    assert len(rt.checkpoints()) == 1
    assert "return sorted(seq)" in (repo / "src/quicksort.py").read_text()
    apply(rt)
    assert rt.session.task.status == "completed"
    assert len(rt.checkpoints()) == 2
    assert "list(sorted(seq))" in (repo / "src/quicksort.py").read_text()

class _QuietInput:
    from contextlib import nullcontext

    def raw_mode(self):
        return self.nullcontext()

    def attach(self, callback):
        return self.nullcontext()


class _ScriptedPrompt:
    def __init__(self, *lines):
        self.lines = iter(lines)
        self.labels = []
        self.input = _QuietInput()

    async def prompt_async(self, label):
        self.labels.append(label)
        return next(self.lines)


def test_repl_y_triggers_resume_and_main_verification(runtime_factory, repo):
    from repopilot.cli.repl import repl
    rt = runtime_factory(delegated_file_responses(
        tool_call("after-approval-read", "read_file", path="src/quicksort.py", start_line=1, end_line=2),
        ModelReply(text="Read the applied file; no tests were executed."),
    ), edit_mode="direct")
    assert asyncio.run(rt.run("Delegate code creation then Main verifies")).status == "approval_required"
    prompt = _ScriptedPrompt("y", "/exit")
    asyncio.run(repl(rt, render(), prompt))
    assert prompt.labels[0].startswith("Apply proposed Patch? [y/n/d/f]")
    assert rt.session.task.status == "completed"
    assert "Read the applied file" in rt.session.task.summary
    assert (repo / "src/quicksort.py").exists()
    # repl() closes the Runtime at /exit, and has already persisted the result.


def test_verified_copy_workflow_remains_manual(runtime_factory, repo):
    rt = runtime_factory(delegated_file_responses(), edit_mode="verified")
    assert asyncio.run(rt.run("Delegate code creation")).status == "approval_required"
    assert rt.session.task.resume_after_patch_approval
    approval = asyncio.run(rt.approve(rt.session.task.patch.patch_id))
    assert approval["status"] == "applied"
    assert rt.session.task.status == "applied"
    assert not rt.session.task.resume_after_patch_approval
    assert rt.session.task.workspace is not None
    assert not (repo / "src/quicksort.py").exists()
    assert len(rt.provider.requests) == 3  # Verified mode keeps approval and continuation separate.


def test_main_todo_remains_unfinished_if_post_approval_work_is_not_done(runtime_factory):
    from repopilot.core.models import TodoItem
    rt = runtime_factory(delegated_file_responses(
        ModelReply(text="Patch was approved; I did not verify it."),
    ), edit_mode="direct")
    assert asyncio.run(rt.run("Delegate code creation then Main validates")).status == "approval_required"
    rt.session.task.todos.append(TodoItem(content="Main must verify the code", status="pending"))
    rt.persist()
    apply(rt)
    assert rt.session.task.status == "paused"
    assert "Unfinished TodoWrite" in rt.session.task.summary
    assert rt.session.task.todos[0].status == "pending"
    assert len(rt.checkpoints()) == 1
