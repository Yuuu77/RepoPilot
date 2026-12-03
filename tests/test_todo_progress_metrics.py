"""TodoWrite + verified read progress + summary accounting regression tests."""
from __future__ import annotations

import asyncio
import json

import pytest

from repopilot.core.context import layered_compact, task_context
from repopilot.core.models import ModelReply, ReadProgress, Session, TodoItem, ToolCall
from repopilot.core.todos import is_complete, record_read, validate_todos


def test_merge_read_ranges_and_detect_duplicate():
    files: dict[str, ReadProgress] = {}
    assert record_read(files, "a.py", "hash1", 5, 1, 2)["already_read_lines"] == 0
    assert record_read(files, "a.py", "hash1", 5, 3, 5)["verified_complete"]
    assert files["a.py"].ranges == [[1, 5]]
    duplicate = record_read(files, "a.py", "hash1", 5, 2, 4)
    assert duplicate["already_read"] and duplicate["already_read_lines"] == 3
    # File edits invalidate old coverage; never pretend stale reads are current.
    new_version = record_read(files, "a.py", "hash2", 6, 1, 1)
    assert not new_version["verified_complete"]
    assert files["a.py"].ranges == [[1, 1]]


def test_file_read_todo_requires_verifiable_completion():
    step = TodoItem(content="读取 src/repopilot/core/runtime.py", status="completed")
    with pytest.raises(ValueError, match="verified"):
        validate_todos([step], {})
    files = {"src/repopilot/core/runtime.py": ReadProgress(
        content_sha256="h", total_lines=2, ranges=[[1, 1]])}
    with pytest.raises(ValueError, match="verified"):
        validate_todos([step], files)
    files["src/repopilot/core/runtime.py"].ranges = [[1, 2]]
    validate_todos([step], files)
    with pytest.raises(ValueError, match="one todo"):
        validate_todos([TodoItem(content="A", status="in_progress"),
                        TodoItem(content="B", status="in_progress")], {})


def test_read_file_returns_eof_and_overlap_feedback(runtime_factory):
    runtime = runtime_factory()

    async def check():
        first = await runtime.registry.execute("read_file", json.dumps({
            "path": "app.py", "start_line": 1, "end_line": 100}), "Coding")
        assert first.success
        assert first.data["total_lines"] == 2
        assert first.data["end_line"] == 2
        assert first.data["eof"] is True
        assert first.data["already_read_lines"] == 0
        assert first.data["verified_complete"] is True
        again = await runtime.registry.execute("read_file", json.dumps({
            "path": "app.py", "start_line": 1, "end_line": 2}), "Coding")
        assert again.success and again.data["already_read_lines"] == 2
        assert again.data["already_read"] is True
        bad = await runtime.registry.execute("read_file", json.dumps({
            "path": "app.py", "start_line": 3, "end_line": 100}), "Coding")
        assert not bad.success and "EOF (2 lines)" in bad.error
        assert is_complete(runtime.session.task.read_progress["app.py"])
    asyncio.run(check())


def test_todo_write_persists_and_prevents_false_read_claim(runtime_factory):
    runtime = runtime_factory()

    async def check():
        premature = await runtime.registry.execute("todo_write", json.dumps({
            "todos": [{"content": "读取 app.py", "status": "completed"}]}), "Coding")
        assert not premature.success
        planning = await runtime.registry.execute("todo_write", json.dumps({
            "todos": [{"content": "读取 app.py", "status": "in_progress"}]}), "Coding")
        assert planning.success
        await runtime.registry.execute("read_file", '{"path":"app.py"}', "Coding")
        done = await runtime.registry.execute("todo_write", json.dumps({
            "todos": [{"content": "读取 app.py", "status": "completed"}]}), "Coding")
        assert done.success
        runtime.persist()
        resumed = runtime.store.load(runtime.session.session_id)
        assert resumed.task.todos[0].status == "completed"
        assert resumed.task.read_progress["app.py"].ranges == [[1, 2]]
        assert "verified_read_progress" in task_context(resumed)
    asyncio.run(check())


def test_compaction_cannot_erase_todos_or_read_progress(tmp_path):
    session = Session(repo="/repo", model="fake")
    session.task.todos = [TodoItem(content="读取 a.py", status="completed")]
    session.task.read_progress["a.py"] = ReadProgress(
        content_sha256="hash", total_lines=2, ranges=[[1, 2]])
    session.messages = [{"role": "user", "content": "read a.py"}]
    for i in range(12):
        session.messages.extend([
            {"role": "assistant", "tool_calls": [{"id": f"call{i}", "type": "function",
             "function": {"name": "read_file", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": f"call{i}", "content": "z" * 1300},
        ])
    async def summarize(_): return "Verified progress must come from the ledger"
    report = asyncio.run(layered_compact(session, tmp_path, limit=4000,
        soft_limit=2500, keep_recent=3, summary_enabled=True, summary_max_chars=2000,
        system="s", tools=[], summarize=summarize))
    assert report["snipped"] > 0
    assert session.task.todos[0].status == "completed"
    assert session.task.read_progress["a.py"].ranges == [[1, 2]]


def test_summary_usage_and_elapsed_are_counted_separately(runtime_factory):
    runtime = runtime_factory([ModelReply(
        text="Only file one has been read", tokens=42, input_tokens=30, output_tokens=12)])
    result = asyncio.run(runtime.summarize_context("History: one file"))
    task = runtime.session.task
    assert "Only file one" in result
    assert task.model_calls == 1
    assert task.summary_calls == task.summary_completed == 1
    assert task.tokens == task.summary_tokens == 42
    assert task.summary_input_tokens == 30
    assert task.summary_output_tokens == 12
    assert task.summary_elapsed >= 0
    events = runtime.store.events(runtime.session.session_id)
    summary = [e for e in events if e["kind"] == "ContextSummaryCompleted"]
    assert len(summary) == 1
    assert summary[0]["data"]["tokens"] == 42
    assert summary[0]["data"]["input_tokens"] == 30
    assert summary[0]["data"]["output_tokens"] == 12


def test_agent_cannot_claim_done_with_unfinished_todos(runtime_factory):
    provider_replies = [
        ModelReply(calls=[ToolCall(id="todo1", name="todo_write", arguments=json.dumps({
            "todos": [{"content": "读取 app.py", "status": "in_progress"}]}))]),
        ModelReply(text="Everything is finished"),
    ]
    runtime = runtime_factory(provider_replies)
    result = asyncio.run(runtime.run("read app.py completely"))
    assert result.status == "paused"
    assert "Unfinished TodoWrite" in result.text
    assert runtime.session.task.todos[0].status == "in_progress"


def test_agent_finishes_after_verified_reads_and_todo_update(runtime_factory):
    provider_replies = [
        ModelReply(calls=[ToolCall(id="todo1", name="todo_write", arguments=json.dumps({
            "todos": [{"content": "读取 app.py", "status": "in_progress"}]}))]),
        ModelReply(calls=[ToolCall(id="read1", name="read_file", arguments=json.dumps({
            "path": "app.py", "start_line": 1, "end_line": 100}))]),
        ModelReply(calls=[ToolCall(id="todo2", name="todo_write", arguments=json.dumps({
            "todos": [{"content": "读取 app.py", "status": "completed"}]}))]),
        ModelReply(text="I have finished the verified file read."),
    ]
    runtime = runtime_factory(provider_replies)
    result = asyncio.run(runtime.run("read app.py completely"))
    assert result.status == "completed"
    assert runtime.session.task.todos[0].status == "completed"
    assert runtime.session.task.read_progress["app.py"].ranges == [[1, 2]]
