"""v12 ID-free sequential Todo interface and S10/backward compatibility."""
from __future__ import annotations

import asyncio
import io
import json

import pytest
from pydantic import ValidationError

from repopilot.agents.roles import BASE, PATCH_TOOLS, WORKER_READ_TOOLS
from repopilot.core.models import ReadProgress, Session
from repopilot.core.todos import (advance_todo, create_simple_plan, record_read,
                                  update_todo)
from repopilot.tools.file_tools import TodoWriteInput


def test_simple_plan_has_runtime_ids_and_serial_dependencies():
    plan = create_simple_plan([], ["Inspect", "Fix", "Verify"], {})
    assert len({item.id for item in plan}) == 3
    assert all(item.id.startswith("todo_") for item in plan)
    assert [t.status for t in plan] == ["in_progress", "pending", "pending"]
    assert [t.owner for t in plan] == ["Coding", None, None]
    assert plan[1].blocked_by == [plan[0].id]
    assert plan[2].blocked_by == [plan[1].id]
    # Idempotent retry must not rewind progress or rotate IDs.
    moved = advance_todo(plan, {}, expected_step=1)
    same = create_simple_plan(moved, ["inspect", "fix", "verify"], {})
    assert same == moved
    assert [t.status for t in same] == ["completed", "in_progress", "pending"]


def test_simple_plan_validation_and_never_silently_replaces_old_work():
    for steps in ([], ["   "], ["A", "a"], ["x"] * 21, ["a" * 301]):
        with pytest.raises(ValueError):
            create_simple_plan([], steps, {})
    current = create_simple_plan([], ["Inspect", "Fix"], {})
    with pytest.raises(ValueError, match="existing Todo plan"):
        create_simple_plan(current, ["A different plan"], {})
    assert [t.status for t in current] == ["in_progress", "pending"]


def test_todo_write_schema_never_exposes_model_assigned_ids():
    with pytest.raises(ValidationError):
        TodoWriteInput.model_validate({"todos": [{"id": "todo_forged", "content": "Inspect"}]})
    with pytest.raises(ValidationError):
        TodoWriteInput.model_validate({"steps": ["A"], "todos": []})
    with pytest.raises(ValidationError):
        TodoWriteInput.model_validate({})
    assert "id" not in TodoWriteInput.model_json_schema()["$defs"]["TodoStepInput"]["properties"]


def test_advance_is_atomic_on_unread_file_and_wrong_owner():
    plan = create_simple_plan([], ["完整读取 app.py", "Summarize"], {})
    with pytest.raises(ValueError, match="verified read_file"):
        advance_todo(plan, {})
    assert [t.status for t in plan] == ["in_progress", "pending"]
    progress: dict[str, ReadProgress] = {}
    record_read(progress, "app.py", "hash", 8, 1, 8)
    advanced = advance_todo(plan, progress, expected_step=1)
    assert [t.status for t in advanced] == ["completed", "in_progress"]
    with pytest.raises(ValueError, match="Stale Todo advance"):
        advance_todo(advanced, progress, expected_step=1)
    advanced[1].owner = "other-agent"
    with pytest.raises(ValueError, match="belongs to"):
        advance_todo(advanced, progress, expected_step=2)
    assert advanced[1].status == "in_progress"


def test_advance_claims_legacy_pending_and_is_noop_after_completion():
    from repopilot.core.models import TodoItem
    todo = TodoItem(content="Review")
    claimed = advance_todo([todo], {}, expected_step=1)
    assert claimed[0].status == "in_progress"
    done = advance_todo(claimed, {}, expected_step=1)
    assert done[0].status == "completed"
    assert advance_todo(done, {}) == done


def test_legacy_dag_can_still_be_updated_by_uuid():
    plan = create_simple_plan([], ["A", "B"], {})
    a = plan[0].id
    # S10 dependencies and owner checks are still authoritative.
    with pytest.raises(ValueError, match="blocked|in_progress"):
        update_todo(plan, {}, plan[1].id, "claim")
    after = update_todo(plan, {}, a, "complete")
    assert after[0].status == "completed"
    assert after[1].status == "pending"


def test_simple_runtime_tools_and_uuid_compatibility(runtime_factory):
    runtime = runtime_factory()

    async def verify():
        created = await runtime.registry.execute(
            "todo_write", json.dumps({"steps": ["Inspect", "Fix", "Verify"]}), "Coding")
        assert created.success, created.error
        assert "id" not in created.data
        assert created.data["current"] == "T1"
        original_ids = [todo.id for todo in runtime.session.task.todos]
        again = await runtime.registry.execute(
            "todo_write", json.dumps({"steps": ["Inspect", "Fix", "Verify"]}), "Coding")
        assert again.success and [todo.id for todo in runtime.session.task.todos] == original_ids
        first = await runtime.registry.execute(
            "todo_advance", json.dumps({"expected_step": 1}), "Coding")
        assert first.success and first.data["current"] == "T2"
        stale = await runtime.registry.execute(
            "todo_advance", json.dumps({"expected_step": 1}), "Coding")
        assert not stale.success and "Stale Todo advance" in stale.error
        assert runtime.session.task.todos[1].status == "in_progress"
        second = await runtime.registry.execute("todo_advance", "{}", "Coding")
        assert second.success and second.data["current"] == "T3"
        complete = await runtime.registry.execute("todo_advance", "{}", "Coding")
        assert complete.success and complete.data["all_completed"] is True
        assert all(todo.status == "completed" for todo in runtime.session.task.todos)
        with pytest.raises(ValidationError):
            TodoWriteInput.model_validate({"todos": [{"id": original_ids[0], "content": "Inspect"}]})

    asyncio.run(verify())


def test_simple_todo_survives_session_resume(runtime_factory):
    rt = runtime_factory()
    async def setup():
        assert (await rt.registry.execute("todo_write", '{"steps":["Inspect","Edit","Test"]}', "Coding")).success
        assert (await rt.registry.execute("todo_advance", "{}", "Coding")).success
    asyncio.run(setup())
    rt.persist()  # Direct registry calls are not Agent Loop calls; persist explicitly.
    sid = rt.session.session_id
    uuids = [item.id for item in rt.session.task.todos]
    resumed = runtime_factory()
    resumed.resume_session(sid)
    assert [item.id for item in resumed.session.task.todos] == uuids
    assert [item.status for item in resumed.session.task.todos] == ["completed", "in_progress", "pending"]
    advanced = asyncio.run(resumed.registry.execute("todo_advance", '{"expected_step":2}', "Coding"))
    assert advanced.success and advanced.data["current"] == "T3"


def test_advanced_short_refs_and_worker_plan_isolation(runtime_factory):
    rt = runtime_factory()
    async def go():
        plan = await rt.registry.execute("todo_write", '{"todos":[{"content":"A"},{"content":"B"}]}', "Coding")
        assert plan.success
        dep = await rt.registry.execute("todo_update", '{"id":"T2","action":"add_dependencies","add_blocked_by":["T1"]}', "Coding")
        assert dep.success and dep.data["ready_task_ids"] == [rt.session.task.todos[0].id]
        invalid = await rt.registry.execute("todo_update", '{"id":"T999","action":"claim"}', "Coding")
        assert not invalid.success and "valid: T1..T2" in invalid.error
    asyncio.run(go())
    assert not {"todo_advance", "todo_write"} & (WORKER_READ_TOOLS | PATCH_TOOLS)
    assert "todo_write(steps" in BASE


def test_llm_todo_note_is_compact_but_ledger_keeps_real_ids(runtime_factory):
    rt = runtime_factory()
    assert asyncio.run(rt.registry.execute(
        "todo_write", '{"steps":["Inspect","Fix","Verify"]}', "Coding")).success
    notes = rt._remembered_notes()
    note = "\n".join(str(item.get("content", "")) for item in notes)
    assert "T1 [>] Inspect" in note
    assert "T2 [ ] Fix" in note
    assert "blockedBy=T1" in note
    assert "todo_" not in note
    assert all(item.id.startswith("todo_") for item in rt.session.task.todos)


def test_v12_simple_plan_auto_continues_patch_and_verifies(runtime_factory, monkeypatch, repo):
    from rich.console import Console
    from repopilot.cli.commands import dispatch
    from repopilot.cli.renderer import Renderer
    from repopilot.core.models import ModelReply, TestResult, ToolCall
    from repopilot.core import runtime as runtime_module

    run_count = []

    async def trusted_test(_policy):
        run_count.append(1)
        return TestResult(success=True, exit_code=0, stdout="1 passed", stderr="",
                          duration=0.01, workspace=str(repo))

    def call(uid, name, **params):
        return ModelReply(calls=[ToolCall(id=uid, name=name,
                                          arguments=json.dumps(params))], tokens=10)

    monkeypatch.setattr(runtime_module, "run_tests", trusted_test)
    rt = runtime_factory([
        call("plan", "todo_write", steps=["Create tests", "Run pytest and report"]),
        call("write", "write_file", path="tests/test_example.py",
             content="def test_ok():\n    assert 1 + 1 == 2\n", rationale="Add tests"),
        call("advance-1", "todo_advance", expected_step=1),
        call("test", "run_tests"),
        call("advance-2", "todo_advance", expected_step=2),
        ModelReply(text="Verified: 1 passed", tokens=10),
    ], edit_mode="direct", trust_tests=True)
    started = asyncio.run(rt.run("Add a test, approve it, then run pytest."))
    assert started.status == "approval_required"
    assert rt.session.task.resume_after_patch_approval
    assert [t.status for t in rt.session.task.todos] == ["in_progress", "pending"]
    assert not (repo / "tests/test_example.py").exists()
    renderer = Renderer(Console(file=io.StringIO(), force_terminal=False))
    assert asyncio.run(dispatch("/approve " + rt.session.task.patch.patch_id, rt, renderer))
    assert len(run_count) == 1
    assert rt.session.task.status == "completed"
    assert all(t.status == "completed" for t in rt.session.task.todos)
    assert "1 passed" in rt.session.task.summary
    assert (repo / "tests/test_example.py").exists()


def test_v12_single_step_patch_does_not_resume(runtime_factory, repo):
    from repopilot.core.models import ModelReply, ToolCall

    rt = runtime_factory([
        ModelReply(calls=[ToolCall(id="plan", name="todo_write",
                                   arguments='{"steps":["Write file"]}')]),
        ModelReply(calls=[ToolCall(id="write", name="write_file",
                                   arguments=json.dumps({"path":"single.py", "content":"x = 1\n",
                                                         "rationale":"Create a one-step file"}))]),
    ], edit_mode="direct")
    assert asyncio.run(rt.run("Create a single file")).status == "approval_required"
    assert not rt.session.task.resume_after_patch_approval
    result = asyncio.run(rt.approve(rt.session.task.patch.patch_id))
    assert result["status"] == "completed"
    assert (repo / "single.py").exists()
