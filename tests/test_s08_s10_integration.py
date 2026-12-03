"""S08 + S10 integration: compaction, DAG evidence, SQLite, and /continue.

Copy this file into RepoPilot/tests/test_s08_s10_integration.py and run:
    python -m pytest -q tests/test_s08_s10_integration.py

No real LLM or API key is used. The project's tests/conftest.py fixture
provides the ScriptedProvider and an isolated temporary SQLite database.
"""
from __future__ import annotations

import asyncio
import hashlib
import json

import pytest

from repopilot.core.context import layered_compact, task_context
from repopilot.core.models import ModelReply, ReadProgress, Session, TodoItem, ToolCall
from repopilot.core.todos import record_read
from repopilot.storage.database import SessionStore


def _setup_compaction_fixture(runtime):
    """Prepare a real S10 DAG and large, syntactically valid tool history."""
    root = runtime.policy.root
    content = (root / "app.py").read_text(encoding="utf-8")
    progress: dict[str, ReadProgress] = {}
    record_read(
        progress, "app.py", hashlib.sha256(content.encode("utf-8")).hexdigest(),
        len(content.splitlines()), 1, len(content.splitlines())
    )

    first = TodoItem(content="完整读取 app.py", status="completed", owner="Coding")
    second = TodoItem(content="分析计算函数", status="pending", blocked_by=[first.id])
    third = TodoItem(
        content="总结函数职责", status="pending",
        blocked_by=[first.id, second.id],
    )
    task = runtime.session.task
    task.goal = "读取、分析和总结 app.py"
    task.status = "paused"
    task.todos = [first, second, third]
    task.read_progress = progress

    runtime.session.messages = [
        {"role": "user", "content": "读取、分析和总结 app.py；只做第一步然后停止。"}
    ]
    # Generate 28 complete assistant/tool batches. This is intentionally
    # synthetic context, not a fake claim that a real model ran these calls.
    for i in range(28):
        call_id = f"read-stress-{i}"
        runtime.session.messages.extend([
            {
                "role": "assistant", "content": None,
                "tool_calls": [
                    {
                        "id": call_id, "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"path": "app.py"}),
                        },
                    }
                ],
            },
            {
                "role": "tool", "tool_call_id": call_id,
                "content": json.dumps({
                    "path": "app.py", "content": "LINE " + str(i) + " " + "A" * 2600,
                }),
            },
        ])
    runtime.persist()
    return [item.id for item in task.todos]


def _assert_s10_state(session, identifiers):
    todos = session.task.todos
    assert [t.id for t in todos] == identifiers
    assert [t.status for t in todos] == ["completed", "pending", "pending"]
    assert [t.owner for t in todos] == ["Coding", None, None]
    assert todos[1].blocked_by == [identifiers[0]]
    assert todos[2].blocked_by == identifiers[:2]
    read = session.task.read_progress["app.py"]
    assert read.total_lines == 2
    assert read.ranges == [[1, 2]]
    context = json.loads(task_context(session))
    assert context["ready_todo_ids"] == [identifiers[1]]
    assert context["verified_read_progress"]["app.py"]["verified_complete"] is True


def test_s08_compaction_preserves_s10_dag_sqlite_and_read_evidence(runtime_factory):
    runtime = runtime_factory([
        ModelReply(
            text="Earlier history summary: app.py read is verified; two tasks remain.",
            tokens=90, input_tokens=60, output_tokens=30,
        ),
    ])
    ids = _setup_compaction_fixture(runtime)
    _assert_s10_state(runtime.session, ids)
    before_bytes = len(json.dumps(runtime.session.messages))

    report = asyncio.run(runtime.compact(force=True))
    assert report["before"] > 24000
    assert report["after"] < report["before"]
    assert report["micro"] > 0
    assert report["snipped"] > 0
    assert report["summarized"] is True
    assert len(json.dumps(runtime.session.messages)) < before_bytes
    assert runtime.session.task.summary_calls == 1
    _assert_s10_state(runtime.session, ids)

    # S08 archival and full original transcript must remain recoverable.
    transcripts = list(
        (runtime.settings.state_dir / "transcripts"
         / runtime.session.session_id).glob("transcript_*.json")
    )
    archives = list(
        (runtime.settings.state_dir / "tool_outputs"
         / runtime.session.session_id).glob("out_*.txt")
    )
    assert transcripts
    assert archives

    # Persisted data must be independent of the compacted message history.
    disk = runtime.store.load(runtime.session.session_id)
    _assert_s10_state(disk, ids)
    assert disk.summary
    assert len(disk.messages) == len(runtime.session.messages)


def test_s08_compacted_session_can_resume_and_complete_s10_tasks(runtime_factory):
    initial = runtime_factory([ModelReply(text="Context summary with verified facts.")])
    ids = _setup_compaction_fixture(initial)
    report = asyncio.run(initial.compact(force=True))
    assert report["summarized"] is True

    # New Runtime, same persisted SQLite path, same session ID.
    later_replies = [
        ModelReply(calls=[
            ToolCall(id="claim-2", name="todo_update",
                     arguments=json.dumps({"id": ids[1], "action": "claim"}))
        ]),
        ModelReply(calls=[
            ToolCall(id="complete-2", name="todo_update",
                     arguments=json.dumps({"id": ids[1], "action": "complete"}))
        ]),
        ModelReply(calls=[
            ToolCall(id="claim-3", name="todo_update",
                     arguments=json.dumps({"id": ids[2], "action": "claim"}))
        ]),
        ModelReply(calls=[
            ToolCall(id="complete-3", name="todo_update",
                     arguments=json.dumps({"id": ids[2], "action": "complete"}))
        ]),
        ModelReply(text="All remaining tasks finished."),
    ]
    resumed = runtime_factory(later_replies)
    resumed.resume_session(initial.session.session_id)
    _assert_s10_state(resumed.session, ids)

    result = asyncio.run(
        resumed.run(
            resumed.session.task.goal, resume=True,
            continue_instruction="继续完成剩余两个步骤。"
        )
    )
    assert result.status == "completed", result.text
    assert [t.id for t in resumed.session.task.todos] == ids
    assert [t.status for t in resumed.session.task.todos] == ["completed"] * 3
    assert resumed.session.task.todos[2].blocked_by == ids[:2]
    assert resumed.session.task.read_progress["app.py"].ranges == [[1, 2]]
    assert not any(
        call["function"]["name"] == "read_file"
        for message in resumed.session.messages
        for call in message.get("tool_calls", [])
        if call["id"] in {"claim-2", "complete-2", "claim-3", "complete-3"}
    )
    assert any(
        m.get("role") == "user"
        and "继续完成剩余两个步骤" in str(m.get("content", ""))
        for m in resumed.session.messages
    )
    persisted = resumed.store.load(resumed.session.session_id)
    assert [t.status for t in persisted.task.todos] == ["completed"] * 3


def test_s08_summary_failure_does_not_corrupt_s10_task_state(runtime_factory):
    runtime = runtime_factory([])
    ids = _setup_compaction_fixture(runtime)
    before = runtime.session.model_dump_json()

    async def summarizer_that_fails(_history):
        raise RuntimeError("summary unavailable")

    with pytest.raises(RuntimeError, match="summary unavailable"):
        asyncio.run(layered_compact(
            runtime.session, runtime.settings.state_dir,
            limit=20000, soft_limit=10000,
            keep_recent=2, summary_enabled=True, summary_max_chars=2000,
            system="", tools=[], summarize=summarizer_that_fails,
            force=True,
        ))
    assert runtime.session.model_dump_json() == before
    _assert_s10_state(runtime.session, ids)


def test_automatic_context_pressure_preserves_s10_ids_and_finishes(runtime_factory):
    """Exercise the actual Agent Loop's automatic S08 path, not just /compact."""
    replies = []
    runtime = runtime_factory()
    identifiers = _setup_compaction_fixture(runtime)
    runtime.settings.context_chars = 65000
    runtime.settings.context_soft_limit = 30000
    runtime.settings.max_model_calls = 20

    replies.extend([
        ModelReply(calls=[ToolCall(
            id="auto-claim2", name="todo_update",
            arguments=json.dumps({"id": identifiers[1], "action": "claim"})
        )]),
        ModelReply(calls=[ToolCall(
            id="auto-complete2", name="todo_update",
            arguments=json.dumps({"id": identifiers[1], "action": "complete"})
        )]),
        ModelReply(calls=[ToolCall(
            id="auto-claim3", name="todo_update",
            arguments=json.dumps({"id": identifiers[2], "action": "claim"})
        )]),
        ModelReply(calls=[ToolCall(
            id="auto-complete3", name="todo_update",
            arguments=json.dumps({"id": identifiers[2], "action": "complete"})
        )]),
        ModelReply(text="Finished the remaining steps after automatic compaction."),
    ])
    iter_replies = iter(replies)

    async def respond(messages, tools, _on_delta):
        # Summary requests have no tools and are separate from Coding calls.
        if not tools:
            return ModelReply(text="Summary: read app.py is verified; two tasks remain.")
        return next(iter_replies)

    runtime.provider.replies = [respond] * 20
    result = asyncio.run(runtime.run(
        runtime.session.task.goal, resume=True,
        continue_instruction="继续未完成的任务。"
    ))
    assert result.status == "completed", result.text
    assert [todo.id for todo in runtime.session.task.todos] == identifiers
    assert all(todo.status == "completed" for todo in runtime.session.task.todos)
    assert runtime.session.task.read_progress["app.py"].ranges == [[1, 2]]
    events = runtime.store.events(runtime.session.session_id)
    assert any(event["kind"] == "ContextArchived" for event in events)
