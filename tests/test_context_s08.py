"""Focused tests for safe S08 context compaction."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from repopilot.core.context import (ToolOutputArchive, _completed_groups, estimated_chars,
                                     layered_compact, micro_compact)
from repopilot.core.models import Session


def history(n: int = 30, chars: int = 1400) -> list[dict]:
    messages = [{"role": "user", "content": "修复登录 Bug，不修改 API"}]
    for i in range(n):
        messages.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{i}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]})
        messages.append({"role": "tool", "tool_call_id": f"call_{i}", "content": f"read{i}:" + "x" * chars})
    return messages


def test_archive_unicode_ranges_and_restart(tmp_path):
    a = ToolOutputArchive(tmp_path, "session_123")
    original = "你好 abc" * 20000
    output_id = a.save(original)
    reloaded = ToolOutputArchive(tmp_path, "session_123")
    pieces = []
    for pos in range(0, len(original), 4000):
        pieces.append(reloaded.read(output_id, pos)["content"])
    assert "".join(pieces) == original
    with pytest.raises(ValueError):
        reloaded.read("../../password")
    with pytest.raises(ValueError):
        reloaded.read(output_id, -1)


def test_micro_compaction_single_user_and_idempotent(tmp_path):
    messages = history()
    before = estimated_chars(messages)
    archive = ToolOutputArchive(tmp_path, "session_123")
    count = micro_compact(messages, archive, keep_recent=3)
    assert count == 26
    assert estimated_chars(messages) < before / 3
    assert micro_compact(messages, archive, keep_recent=3) == 0
    assert messages[-1]["content"].startswith("read29:")
    assert len(_completed_groups(messages)) == 31
    assert len(list(archive.directory.glob("*.txt"))) == 26


def test_multi_call_group_boundary(tmp_path):
    session = Session(repo="/repo", model="mock")
    session.messages = [{"role": "user", "content": "fix"}, {"role": "assistant", "content": None,
                         "tool_calls": [{"id": "a"}, {"id": "b"}]},
                        {"role": "tool", "tool_call_id": "a", "content": "one" * 300},
                        {"role": "tool", "tool_call_id": "b", "content": "two" * 300}]
    for i in range(10):
        batch = history(1)[1:]
        batch[0]["tool_calls"][0]["id"] = f"batch_{i}"
        batch[1]["tool_call_id"] = f"batch_{i}"
        session.messages += batch
    async def summarizer(text):
        return "Goal fix; tests pending"
    report = asyncio.run(layered_compact(session, tmp_path, limit=5000, soft_limit=2500,
                 keep_recent=3, summary_enabled=True, summary_max_chars=4000,
                 system="", tools=[], summarize=summarizer))
    assert report["after"] < report["before"]
    # No orphaned tool result after replacing complete groups.
    seen = set()
    for message in session.messages:
        seen.update(c["id"] for c in message.get("tool_calls", []))
        if message.get("role") == "tool":
            assert message["tool_call_id"] in seen


def test_summary_failure_leaves_session_unmodified(tmp_path):
    session = Session(repo="/repo", model="mock")
    session.messages = history()
    original = session.model_dump_json()
    async def failing(_):
        raise RuntimeError("Summarizer unavailable")
    with pytest.raises(RuntimeError, match="unavailable"):
        asyncio.run(layered_compact(session, tmp_path, limit=5000, soft_limit=2500,
                    keep_recent=3, summary_enabled=True, summary_max_chars=4000,
                    system="", tools=[], summarize=failing))
    assert session.model_dump_json() == original


def test_summary_preserves_goal_and_history(tmp_path):
    session = Session(repo="/repo", model="mock")
    session.task.goal = "修复登录 Bug，不修改 API"
    session.messages = history()
    inputs = []
    async def summary(prompt):
        inputs.append(prompt)
        return "Current Goal: 修复登录 Bug\nUser Constraints: 不修改 API\nNext Steps: pytest"
    report = asyncio.run(layered_compact(session, tmp_path, limit=6000, soft_limit=4000,
                 keep_recent=3, summary_enabled=True, summary_max_chars=4000,
                 system="system", tools=[], summarize=summary))
    assert report["summarized"] and report["snipped"] > 0
    assert "修复登录" in session.summary
    assert session.messages[0]["role"] == "user"
    assert inputs and len(inputs[0]) < 18000
    assert list((tmp_path / "transcripts" / session.session_id).glob("*.json"))


def test_open_batch_never_snipped(tmp_path):
    session = Session(repo="/repo", model="mock")
    session.messages = history(10)
    session.messages.extend([{"role": "assistant", "tool_calls": [{"id": "pending"}] }])
    async def summary(_): return "Current Goal: fix"
    asyncio.run(layered_compact(session, tmp_path, limit=5000, soft_limit=3000,
                keep_recent=3, summary_enabled=True, summary_max_chars=4000,
                system="", tools=[], summarize=summary))
    assert session.messages[-1]["tool_calls"][0]["id"] == "pending"


def test_patch_and_approval_state_not_changed(tmp_path):
    session = Session(repo="/repo", model="mock")
    session.task.status = "approval_required"
    session.task.approved_hash = None
    session.task.checkpoint_id = "checkpoint-123"
    session.messages = history()
    task_before = session.task.model_dump()
    async def summarize(_):
        return "Current Goal: fix; waiting for user approval"
    asyncio.run(layered_compact(session, tmp_path, limit=6000, soft_limit=3000,
                keep_recent=3, summary_enabled=True, summary_max_chars=4000,
                system="", tools=[], summarize=summarize))
    assert session.task.model_dump() == task_before


def test_context_request_size_includes_system_and_tools():
    messages = [{"role": "user", "content": "test"}]
    assert estimated_chars(messages, system="x" * 3000, tools=[{"name": "read_file"}]) > 3000
