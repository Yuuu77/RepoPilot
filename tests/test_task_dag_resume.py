"""S10-style stable Todo IDs, dependency DAG, evidence gating and resume."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from repopilot.core.models import ModelReply, ReadProgress, Session, TodoItem, ToolCall
from repopilot.core.todos import apply_todo_write, record_read, update_todo, validate_todos
from repopilot.tools.file_tools import TodoWriteInput


def step(content: str, status: str = "pending", **kw):
    return SimpleNamespace(id=kw.get("id"), content=content, status=status,
                           blocked_by=kw.get("blocked_by"))


def test_todo_ids_stable_and_legacy_updates_preserve_identity():
    plan = apply_todo_write([], [step("Read A", "in_progress"), step("Read B")], {})
    assert plan[0].id.startswith("todo_")
    assert plan[0].id != plan[1].id
    assert plan[0].owner == "Coding"
    renewed = apply_todo_write(plan, [step("Read A", "completed"), step("Read B")], {})
    assert [item.id for item in renewed] == [item.id for item in plan]
    assert renewed[0].status == "completed"


def test_todo_write_cannot_silently_delete_or_replace_unfinished_tasks():
    plan = apply_todo_write([], [step("Read A", "in_progress"), step("Read B")], {})
    for snapshot in ([], [step("Read A", "completed")],
                     [step("Read A", "completed"), step("Read C")]):
        with pytest.raises(ValueError, match="silently remove"):
            apply_todo_write(plan, snapshot, {})
    assert [item.status for item in plan] == ["in_progress", "pending"]


def test_todo_cannot_forge_id_owner_or_direct_completion():
    with pytest.raises(ValidationError):
        TodoWriteInput.model_validate({"todos": [{
            "content": "Read A", "status": "pending", "owner": "other-agent"
        }]})
    with pytest.raises(ValueError, match="Unknown Todo ID"):
        apply_todo_write([], [step("Read A", id="todo_model_generated")], {})
    with pytest.raises(ValueError, match="before completion"):
        apply_todo_write([], [step("Read A", "completed")], {})


def test_snapshot_cannot_remove_existing_blockers():
    plan = apply_todo_write([], [step("A"), step("B")], {})
    a, b = plan[0].id, plan[1].id
    plan = update_todo(plan, {}, b, "add_dependencies", add_blocked_by=[a])
    with pytest.raises(ValueError, match="silently remove existing Todo dependencies"):
        apply_todo_write(plan, [step("A"), step("B", blocked_by=[])], {})
    assert plan[1].blocked_by == [a]


def test_task_dag_blocks_claim_and_detects_cycles():
    plan = apply_todo_write([], [step("Fix code"), step("Run tests")], {})
    first, second = plan[0].id, plan[1].id
    plan = update_todo(plan, {}, second, "add_dependencies", add_blocked_by=[first])
    with pytest.raises(ValueError, match="blocked"):
        update_todo(plan, {}, second, "claim")
    with pytest.raises(ValueError, match="cycle"):
        update_todo(plan, {}, first, "add_dependencies", add_blocked_by=[second])
    with pytest.raises(ValueError, match="itself"):
        update_todo(plan, {}, first, "add_dependencies", add_blocked_by=[first])
    with pytest.raises(ValueError, match="Unknown dependency"):
        update_todo(plan, {}, first, "add_dependencies", add_blocked_by=["todo_unknown"])
    plan = update_todo(plan, {}, first, "claim")
    with pytest.raises(ValueError, match="in_progress"):
        update_todo(plan, {}, second, "claim")
    plan = update_todo(plan, {}, first, "complete")
    plan = update_todo(plan, {}, second, "claim")
    assert plan[1].owner == "Coding"
    plan = update_todo(plan, {}, second, "complete")
    assert all(item.status == "completed" for item in plan)


def test_read_file_evidence_still_guards_atomic_task_completion():
    plan = apply_todo_write([], [step("完整读取 src/app.py")], {})
    task_id = plan[0].id
    plan = update_todo(plan, {}, task_id, "claim")
    progress: dict[str, ReadProgress] = {}
    record_read(progress, "src/app.py", "hash", 115, 1, 100)
    with pytest.raises(ValueError, match="verified read_file"):
        update_todo(plan, progress, task_id, "complete")
    record_read(progress, "src/app.py", "hash", 115, 101, 115)
    plan = update_todo(plan, progress, task_id, "complete")
    assert plan[0].status == "completed"


def test_wrong_owner_cannot_complete_another_agent_task():
    task = TodoItem(content="Inspect code", status="in_progress", owner="other-agent")
    with pytest.raises(ValueError, match="belongs to"):
        update_todo([task], {}, task.id, "complete", actor="Coding")


def test_legacy_session_gets_stable_id_on_save_reload():
    old = Session(repo="/repo", model="fake").model_dump()
    old["task"]["todos"] = [{"content": "Inspect code", "status": "pending"}]
    restored = Session.model_validate(old)
    identifier = restored.task.todos[0].id
    assert identifier.startswith("todo_")
    assert Session.model_validate_json(restored.model_dump_json()).task.todos[0].id == identifier


def test_runtime_tool_updates_are_transactional(runtime_factory):
    runtime = runtime_factory()

    async def check():
        created = await runtime.registry.execute("todo_write", json.dumps({
            "todos": [{"content": "Inspect A"}, {"content": "Inspect B"}]
        }), "Coding")
        assert created.success
        a, b = [item["id"] for item in created.data["todos"]]
        assert set(created.data["ready_task_ids"]) == {a, b}
        blocked = await runtime.registry.execute("todo_update", json.dumps({
            "id": b, "action": "add_dependencies", "add_blocked_by": [a]
        }), "Coding")
        assert blocked.success and blocked.data["ready_task_ids"] == [a]
        failed = await runtime.registry.execute("todo_write", '{"todos":[]}', "Coding")
        assert not failed.success and "silently remove" in failed.error
        assert len(runtime.session.task.todos) == 2
        claim = await runtime.registry.execute("todo_update", json.dumps({
            "id": b, "action": "claim"
        }), "Coding")
        assert not claim.success
        first = await runtime.registry.execute("todo_update", json.dumps({
            "id": a, "action": "claim"
        }), "Coding")
        assert first.success
        completed = await runtime.registry.execute("todo_update", json.dumps({
            "id": a, "action": "complete"
        }), "Coding")
        assert completed.success
        assert completed.data["ready_task_ids"] == [b]
    asyncio.run(check())


def test_resume_reuses_state_and_user_continuation_overrides_pause(runtime_factory):
    initial = [
        ModelReply(calls=[ToolCall(id="todo1", name="todo_write", arguments=json.dumps({
            "todos": [
                {"content": "完整读取 app.py", "status": "in_progress"},
                {"content": "Summarize code", "status": "pending"},
            ]
        }))]),
        ModelReply(calls=[ToolCall(id="read1", name="read_file", arguments=json.dumps({
            "path": "app.py", "start_line": 1, "end_line": 100,
        }))]),
        ModelReply(calls=[ToolCall(id="todo2", name="todo_write", arguments=json.dumps({
            "todos": [
                {"content": "完整读取 app.py", "status": "completed"},
                {"content": "Summarize code", "status": "pending"},
            ]
        }))]),
        ModelReply(text="First stage complete; stopping as initially requested."),
    ]
    runtime = runtime_factory(initial)
    paused = asyncio.run(runtime.run("Read app.py, but stop after step one."))
    assert paused.status == "paused"
    sid = runtime.session.session_id
    before = runtime.session.task.todos
    second_id = before[1].id
    assert before[0].status == "completed"
    assert runtime.session.task.read_progress["app.py"].ranges == [[1, 2]]

    continuation = [
        ModelReply(calls=[ToolCall(id="claim3", name="todo_update", arguments=json.dumps({
            "id": second_id, "action": "claim"
        }))]),
        ModelReply(calls=[ToolCall(id="complete3", name="todo_update", arguments=json.dumps({
            "id": second_id, "action": "complete"
        }))]),
        ModelReply(text="All steps have been completed."),
    ]
    resumed = runtime_factory(continuation)
    resumed.resume_session(sid)
    assert resumed.session.task.todos[0].id == before[0].id
    assert resumed.session.task.read_progress["app.py"].ranges == [[1, 2]]
    result = asyncio.run(resumed.run(resumed.session.task.goal, resume=True,
                                     continue_instruction="继续剩余任务。"))
    assert result.status == "completed"
    assert all(t.status == "completed" for t in resumed.session.task.todos)
    assert resumed.session.task.read_progress["app.py"].ranges == [[1, 2]]
    assert resumed.session.messages[-1]["role"] == "assistant"
    assert any(m.get("role") == "user" and "继续剩余任务" in m.get("content", "")
               for m in resumed.session.messages)
    # No new read_file call was needed to reconstruct the previous progress.
    assert not any(m.get("role") == "assistant" and any(
        call["function"]["name"] == "read_file" for call in m.get("tool_calls", []))
        for m in resumed.session.messages[len(runtime.session.messages):])
