"""Completion follows approved file delivery for delegated repairs."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from conftest import submit_worker_changes
from repopilot.core.models import ModelReply, TestResult as RunTestResult, ToolCall


def call(call_id, name, **arguments):
    return ModelReply(calls=[ToolCall(id=call_id, name=name,
                                      arguments=json.dumps(arguments))], tokens=10)


def assignment(path, *, required=True, require_file=True):
    return {
        "label": f"Prepare {path}",
        "prompt": f"Implement {path}",
        "write_files": [path],
        "required_files": [path] if require_file else [],
        "required": required,
    }


def worker_file(path):
    return submit_worker_changes(call(
        "draft", "write_file", path=path, content="value = 1\n", rationale="Deliver required file",
    ))


@pytest.fixture
def passing_tests(monkeypatch):
    async def verify(policy):
        return RunTestResult(success=True, exit_code=0, stdout="1 passed", stderr="",
                             duration=0.01, workspace=str(policy.root))

    monkeypatch.setattr("repopilot.core.runtime.run_tests", verify)


def test_approval_of_main_repair_resumes_with_required_worker_files_missing(runtime_factory, repo):
    allocation = "tests/test_allocation.py"
    ledger = "tests/test_ledger.py"
    replenishment = "tests/test_replenishment.py"
    goal = "Create tests for allocation, ledger, and replenishment"

    async def resolve(_messages, _tools, _delta):
        failed = rt.session.task.worker_batches[0].workers[-1]
        assert failed.status == "failed"
        return call("resolve", "resolve_worker_failure", worker_id=failed.worker_id,
                    evidence="The main agent is taking over this file.")

    async def combine(messages, _tools, _delta):
        assert any(message["role"] in {"user", "system"}
                   and all(path in str(message.get("content", "")) for path in (allocation, ledger))
                   for message in messages)
        workers = rt.session.task.worker_batches[0].workers
        return call("combine", "propose_worker_patches", worker_ids=[w.worker_id for w in workers[:2]])

    rt = runtime_factory([
        call("delegate", "task", tasks=[assignment(p) for p in (allocation, ledger, replenishment)]),
        worker_file(allocation),
        worker_file(ledger),
        RuntimeError("Worker could not complete the request"),
        resolve,
        call("repair", "write_file", path=replenishment, content="value = 1\n",
             rationale="Complete the failed Worker's file"),
        combine,
        ModelReply(text="All three files were delivered."),
    ], edit_mode="direct")
    rt.settings.worker_max_concurrency = 1

    async def check():
        first = await rt.run(goal)
        assert first.status == "approval_required", first.text
        assert not rt.session.task.todos
        approval = await rt.approve(first.patch_id)
        assert (repo / replenishment).exists()
        assert all(not (repo / p).exists() for p in (allocation, ledger))
        assert approval["status"] == "paused"
        assert rt.session.task.resume_after_patch_approval

        second = await rt.run(goal, resume=True)
        assert second.status == "approval_required", second.text
        assert second.patch_id != first.patch_id
        approval = await rt.approve(second.patch_id)
        assert approval["status"] == "paused"
        result = await rt.run(goal, resume=True)
        assert result.status == "completed", result.text
        assert all((repo / p).exists() for p in (allocation, ledger, replenishment))
        assert len(rt.checkpoints()) == 2

    asyncio.run(check())


def test_worker_candidate_alone_cannot_finish_task(runtime_factory, repo):
    path = "unapplied.py"
    rt = runtime_factory([
        call("delegate", "task", tasks=[assignment(path)]),
        worker_file(path),
        ModelReply(text="The repair is done."),
    ], edit_mode="direct")

    result = asyncio.run(rt.run(f"Create {path}"))
    assert not (repo / path).exists()
    assert result.status == "paused"
    assert path in result.text


def test_resolving_worker_failure_does_not_deliver_required_file(runtime_factory, repo):
    path = "owed.py"

    async def resolve(_messages, _tools, _delta):
        failed = rt.session.task.worker_batches[0].workers[0]
        return call("resolve", "resolve_worker_failure", worker_id=failed.worker_id,
                    evidence="The main agent will finish this file.")

    rt = runtime_factory([
        call("delegate", "task", tasks=[assignment(path)]),
        RuntimeError("Worker unavailable"),
        resolve,
        ModelReply(text="The repair is done."),
    ], edit_mode="direct")

    result = asyncio.run(rt.run(f"Create {path}"))
    assert not (repo / path).exists()
    assert result.status == "paused"
    assert path in result.text


def test_passing_direct_tests_keep_task_open_while_delivery_is_partial(
    runtime_factory, repo, passing_tests,
):
    goal = "Deliver both files"
    rt = runtime_factory([
        call("delegate", "task", tasks=[assignment("first.py"), assignment("second.py")]),
        worker_file("first.py"),
        worker_file("second.py"),
        call("repair", "write_file", path="first.py", content="value = 1\n",
             rationale="Apply the first part"),
    ], edit_mode="direct", trust_tests=True)
    rt.settings.worker_max_concurrency = 1

    async def check():
        proposal = await rt.run(goal)
        assert proposal.status == "approval_required", proposal.text
        await rt.approve(proposal.patch_id)
        assert (repo / "first.py").exists()
        assert not (repo / "second.py").exists()

        verification = await rt.test_workspace(feedback=False)
        assert verification.success
        assert rt.session.task.status == "paused"
        assert "second.py" in rt.session.task.summary

    asyncio.run(check())


def test_verified_partial_patch_counts_after_commit_and_allows_manual_resume(
    runtime_factory, repo, passing_tests,
):
    goal = "Deliver both files using verified patches"
    rt = runtime_factory([
        call("delegate", "task", tasks=[assignment("first.py"), assignment("second.py")]),
        worker_file("first.py"),
        worker_file("second.py"),
        call("first", "write_file", path="first.py", content="value = 1\n",
             rationale="Apply the first part"),
        call("second", "write_file", path="second.py", content="value = 2\n",
             rationale="Apply the second part"),
    ], edit_mode="verified", trust_tests=True)
    rt.settings.worker_max_concurrency = 1

    async def check():
        first = await rt.run(goal)
        assert first.status == "approval_required", first.text
        approval = await rt.approve(first.patch_id)
        assert approval["status"] == "applied"
        assert rt.session.task.test.success
        assert (Path(approval["workspace"]) / "first.py").exists()
        assert not (repo / "first.py").exists()

        rt.commit(first.patch_id)
        assert rt.session.task.status == "paused"
        assert len(rt.provider.requests) == 4
        assert (repo / "first.py").exists()
        assert not (repo / "second.py").exists()

        second = await rt.run(goal, resume=True)
        assert second.status == "approval_required", second.text
        approval = await rt.approve(second.patch_id)
        assert approval["status"] == "applied"
        assert not (repo / "second.py").exists()
        rt.commit(second.patch_id)
        assert rt.session.task.status == "completed"
        assert (repo / "second.py").exists()
        assert len(rt.provider.requests) == 5

    asyncio.run(check())


@pytest.mark.parametrize(("required", "require_file"), [(False, True), (True, False)])
def test_optional_worker_output_does_not_block_completion(runtime_factory, required, require_file):
    path = "suggestion.py"
    rt = runtime_factory([
        call("delegate", "task", tasks=[assignment(path, required=required, require_file=require_file)]),
        worker_file(path),
        ModelReply(text="Review complete."),
    ], edit_mode="direct")

    result = asyncio.run(rt.run("Review an optional suggestion"))
    assert result.status == "completed", result.text


def test_resuming_legacy_task_recovers_approved_delivery_evidence(runtime_factory):
    goal = "Deliver both files"
    rt = runtime_factory([
        call("delegate", "task", tasks=[assignment("first.py"), assignment("second.py")]),
        worker_file("first.py"),
        worker_file("second.py"),
        call("first", "write_file", path="first.py", content="value = 1\n",
             rationale="Apply the first part"),
    ], edit_mode="direct")
    rt.settings.worker_max_concurrency = 1

    async def check():
        result = await rt.run(goal)
        await rt.approve(result.patch_id)
        session_id = rt.session.session_id
        legacy = rt.session.model_dump(mode="json")
        legacy["task"].pop("applied_patch_files")
        legacy["task"].update(status="completed", auto_continue_approvals=False,
                              resume_after_patch_approval=False)
        with rt.store.db:
            rt.store.db.execute("UPDATE sessions SET data = ? WHERE id = ?",
                                (json.dumps(legacy), session_id))

        rt.resume_session(session_id)
        assert rt.session.task.status == "paused"
        assert rt.session.task.missing_required_worker_files() == ["second.py"]
        assert len(rt.checkpoints()) == 1

    asyncio.run(check())


def test_undo_revokes_coverage_for_only_the_undone_checkpoint(runtime_factory, repo):
    goal = "Deliver both files"
    rt = runtime_factory([
        call("delegate", "task", tasks=[assignment("first.py"), assignment("second.py")]),
        worker_file("first.py"),
        worker_file("second.py"),
        call("first", "write_file", path="first.py", content="value = 1\n",
             rationale="Apply the first part"),
        call("revise", "write_file", path="first.py", content="value = 2\n",
             rationale="Revise the first part"),
    ], edit_mode="direct")
    rt.settings.worker_max_concurrency = 1

    async def check():
        first = await rt.run(goal)
        await rt.approve(first.patch_id)
        second = await rt.run(goal, resume=True)
        await rt.approve(second.patch_id)

        rt.undo()
        assert (repo / "first.py").read_text() == "value = 1\n"
        assert rt.session.task.missing_required_worker_files() == ["second.py"]
        rt.undo()
        assert not (repo / "first.py").exists()
        assert rt.session.task.missing_required_worker_files() == ["first.py", "second.py"]

    asyncio.run(check())
