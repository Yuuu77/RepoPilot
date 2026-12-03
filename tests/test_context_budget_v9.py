"""Regression tests: Coding request, compressor, and CLI share one budget."""
from __future__ import annotations

import asyncio
import json

from repopilot.core.context import (estimated_chars, layered_compact,
                                    request_context_parts)
from repopilot.core.models import ModelReply, Session, TodoItem


def _history(groups: int = 18, result_chars: int = 1600) -> list[dict]:
    result: list[dict] = [{"role": "user", "content": "Inspect app.py; no changes."}]
    for i in range(groups):
        call_id = f"read_{i}"
        result.extend([
            {"role": "assistant", "content": None, "tool_calls": [{"id": call_id,
             "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": call_id,
             "content": f"File {i}: " + "z" * result_chars},
        ])
    return result


def test_budget_components_exactly_match_legacy_full_estimate():
    messages = [{"role": "user", "content": "读取文件"}]
    notes = [{"role": "assistant", "content": "Memory/记忆"},
             {"role": "assistant", "content": "TODO: 测试"}]
    tools = [{"type": "function", "function": {"name": "read_file",
             "parameters": {"type": "object"}}}]
    parts = request_context_parts(messages, notes=notes, system="System\n状态", tools=tools)
    assert parts["total"] == estimated_chars(notes + messages, "System\n状态", tools)
    assert sum(parts[key] for key in ("messages", "notes", "system", "tools")) == parts["total"]
    assert parts["notes"] > len(json.dumps(notes, ensure_ascii=False)) - 2
    no_notes = request_context_parts(messages, system="S", tools=[])
    assert no_notes["notes"] == 0
    assert no_notes["total"] == estimated_chars(messages, "S", [])


def test_compactor_uses_real_injected_notes_even_with_small_history(tmp_path):
    session = Session(repo="/repo", model="mock")
    session.messages = [{"role": "user", "content": "small"}]
    notes = [{"role": "assistant", "content": "M" * 7500}]
    system = "System" * 300
    tools = [{"name": "read_file", "description": "R" * 200}]
    measure = lambda: (notes, system)
    expected = request_context_parts(session.messages, notes=notes, system=system, tools=tools)["total"]
    assert estimated_chars(session.messages, system, tools) < expected
    report = asyncio.run(layered_compact(
        session, tmp_path, limit=9500, soft_limit=4000, keep_recent=3,
        summary_enabled=False, summary_max_chars=4000, system=system, tools=tools,
        summarize=None, request_context=measure))
    assert report["before"] == expected
    assert report["after"] == expected  # fixed notes are not silently discarded
    assert report["snipped"] == report["micro"] == 0


def test_compaction_recounts_notes_after_llm_summary(tmp_path):
    session = Session(repo="/repo", model="mock")
    session.messages = _history()
    original_summary = session.summary
    notes = lambda: ([{"role": "assistant", "content": "summary: " + session.summary}]
                     if session.summary else [])
    async def summarize(_):
        return "Summary grew: " + "S" * 5500
    tools = [{"name": "read_file"}]
    before = request_context_parts(session.messages, notes=notes(), system="system", tools=tools)["total"]
    report = asyncio.run(layered_compact(
        session, tmp_path, limit=15000, soft_limit=10000, keep_recent=2,
        summary_enabled=True, summary_max_chars=6000, system="system", tools=tools,
        summarize=summarize, force=True,
        request_context=lambda: (notes(), "system")))
    assert report["summarized"] and report["snipped"] > 0
    assert session.summary != original_summary
    expected_after = request_context_parts(session.messages, notes=notes(), system="system", tools=tools)["total"]
    assert report["before"] == before
    assert report["after"] == expected_after
    assert report["after"] >= len(session.summary)
    # Accounting cannot "forget" the newly re-injected summary.
    assert report["after"] != estimated_chars(session.messages, "system", tools)


def test_runtime_manual_compaction_matches_live_request_before_and_after(runtime_factory):
    runtime = runtime_factory([ModelReply(text="Summary: one file examined; tests pending")])
    runtime.session.messages = _history()
    runtime.session.task.todos = [TodoItem(content="Inspect app.py", status="completed")]
    runtime.session.summary = "prior summary" * 90
    runtime.recalled_memory_note = lambda: "Project memory: " + "x" * 750
    before_parts = runtime.coding_context_budget()
    assert before_parts["notes"] > 2000
    report = asyncio.run(runtime.compact(force=True))
    after_parts = runtime.coding_context_budget()
    assert report["before"] == before_parts["total"]
    assert report["after"] == after_parts["total"]
    assert report["after"] < report["before"]
    assert runtime.session.task.summary_calls == 1
    assert after_parts["notes"] > 0


def test_agent_checks_same_exact_budget_sent_to_model(runtime_factory):
    runtime = runtime_factory()
    runtime.recalled_memory_note = lambda: "Memory test: " + "x" * 900
    runtime.session.summary = "Prior summary " * 80
    recorded = []

    async def check(messages, tools, on_delta):
        budget = runtime.coding_context_budget()
        actual = estimated_chars(messages[1:], messages[0]["content"], tools)
        recorded.append((budget["total"], actual))
        return ModelReply(text="Done")

    runtime.provider.replies = [check]
    result = asyncio.run(runtime.run("Inspect without changes"))
    assert result.status == "completed"
    assert recorded and recorded[0][0] == recorded[0][1]


def test_auto_compact_triggers_from_notes_not_only_messages(runtime_factory):
    runtime = runtime_factory([ModelReply(text="Done")])
    runtime.settings.context_chars = 50000
    runtime.settings.context_soft_limit = 6000
    runtime.recalled_memory_note = lambda: "Memory: " + "x" * 7000
    calls = []
    original = runtime.compact
    async def track_compact(**kwargs):
        result = await original(**kwargs)
        calls.append(result)
        return result
    runtime.compact = track_compact
    result = asyncio.run(runtime.run("small question"))
    assert result.status == "completed"
    assert len(calls) == 1
    assert calls[0]["before"] >= 7000
    assert calls[0]["after"] == calls[0]["before"]  # nothing historical to snip


def test_context_over_budget_reports_matching_components(runtime_factory):
    runtime = runtime_factory([])
    runtime.settings.context_chars = 4000
    runtime.settings.context_soft_limit = 2500
    runtime.recalled_memory_note = lambda: "long note:" + "x" * 9000
    result = asyncio.run(runtime.run("Brief request"))
    assert result.status == "failed"
    assert "total=" in result.text and "notes=" in result.text
    assert runtime.session.task.model_calls == 0


def test_status_shows_live_request_breakdown(runtime_factory):
    import io
    from rich.console import Console
    from repopilot.cli.commands import dispatch
    from repopilot.cli.renderer import Renderer

    runtime = runtime_factory()
    runtime.session.summary = "Earlier verified note"
    runtime.recalled_memory_note = lambda: "Recalled project specification"
    out = io.StringIO()
    result = asyncio.run(dispatch(
        "/status", runtime,
        Renderer(Console(file=out, force_terminal=False, force_jupyter=False,
                         width=200)),
    ))
    assert result is True
    raw = out.getvalue()
    assert "request_context_chars" in raw
    assert "context_budget_breakdown" in raw
    # Rich may wrap lines visually, but the reported values must be the same
    # as the shared live request calculator.
    parts = runtime.coding_context_budget()
    assert str(parts["total"]) in raw
