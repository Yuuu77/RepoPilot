"""Worker integration through the model-facing tools, without live API requests."""
from __future__ import annotations

import asyncio
from dataclasses import replace
import hashlib
import io
import json
import re

import httpx
import pytest
from rich.console import Console

from conftest import ScriptedProvider, submit_worker_changes
from repopilot.agents.roles import CODING_TOOLS
from repopilot.cli.renderer import Renderer
from repopilot.config import Settings
from repopilot.core.context import ToolOutputArchive
from repopilot.core.events import Event
from repopilot.core.models import ModelReply, ToolCall, WorkerBatch, WorkerRecord
from repopilot.core.runtime import Runtime


def call(call_id: str, tool: str, **arguments) -> ModelReply:
    return ModelReply(calls=[ToolCall(id=call_id, name=tool,
                                      arguments=json.dumps(arguments))], tokens=10)


def job(prompt: str, *write_files: str) -> dict:
    return {"label": prompt, "prompt": prompt, "write_files": list(write_files)}


def delegate(prompt: str, *write_files: str) -> ModelReply:
    return call("delegate", "task", tasks=[job(prompt, *write_files)])


async def execute(runtime, tool: str, **arguments):
    return await runtime.registry.execute(tool, json.dumps(arguments), "Coding", CODING_TOOLS)


def run(runtime, goal="Investigate app.py"):
    return asyncio.run(runtime.run(goal))


def tool_results(messages):
    return [json.loads(m["content"]) for m in messages if m["role"] == "tool"]


def test_worker_parallel_batch_limits_concurrency_and_isolates_context(runtime_factory):
    async def scenario():
        jobs = [job("Investigate first module"), job("Investigate second module"),
                job("Investigate third module")]
        arrived = asyncio.Event()
        active = set()
        started = set()
        peak = 0
        events = []

        async def worker_turn(messages, tools, _delta):
            nonlocal peak
            matched = [j["prompt"] for j in jobs if j["prompt"] in str(messages)]
            assert len(matched) == 1
            assert "Inspect three modules" in str(messages)
            assert "Earlier unrelated conversation" not in str(messages)
            assert {"read_file", "search_code"} <= {t["function"]["name"] for t in tools}
            prompt = matched[0]
            started.add(prompt)
            active.add(prompt)
            peak = max(peak, len(active))
            try:
                if len(active) == 2:
                    arrived.set()
                await asyncio.wait_for(arrived.wait(), 2)
                await asyncio.sleep(0)
                return ModelReply(text=f"Report for {prompt}", tokens=10)
            finally:
                active.remove(prompt)

        rt = runtime_factory([
            call("delegate", "task", tasks=jobs),
            worker_turn, worker_turn, worker_turn,
            ModelReply(text="Combined the findings.", tokens=10),
        ], listener=events.append)
        rt.session.messages.append({"role": "user", "content": "Earlier unrelated conversation"})
        rt.settings.worker_max_concurrency = 2
        result = await rt.run("Inspect three modules")

        assert result.status == "completed", result.text
        assert started == {j["prompt"] for j in jobs}
        assert peak == 2
        assert rt.session.task.model_calls == 5
        assert rt.session.task.tool_calls == 1
        assert rt.session.task.tokens == 50
        saved = rt.store.load(rt.session.session_id).task.worker_batches[-1]
        assert [w.report for w in saved.workers] == [
            f"Report for {j['prompt']}" for j in jobs
        ]
        started_events = [event for event in events if event.kind == "WorkerStarted"]
        assert len(started_events) == 3
        assert {e.data["worker_id"] for e in started_events} == {w.worker_id for w in saved.workers}
        assert len({e.data["batch_id"] for e in started_events}) == 1
        assert all(e.agent == "Worker" for e in started_events)

    asyncio.run(scenario())


def test_worker_sees_original_requirement_omitted_by_main(runtime_factory):
    goal = "Fix windows.py. Align windows to start and truncate the final window to stop."
    assignment = "Fix the window alignment in windows.py."
    main_goal = "Main-only orchestration: delegate the task.\n" + goal

    async def worker_turn(messages, _tools, _delta):
        assert {"role": "user", "content": "[Original user request]\n" + goal} in messages
        assert messages[-1] == {"role": "user", "content": assignment}
        assert all("Main-only orchestration" not in str(message) for message in messages)
        return ModelReply(text="Check alignment and the truncated final window.", tokens=10)

    rt = runtime_factory([
        delegate(assignment, "windows.py"),
        worker_turn,
        ModelReply(text="Reviewed the window requirements.", tokens=10),
    ])
    result = asyncio.run(rt.run(main_goal, original_user_text=goal))
    assert result.status == "completed", result.text
    worker = rt.session.task.worker_batches[0].workers[0]
    assert worker.prompt == assignment
    assert worker.status == "completed"
    assert rt.store.load(rt.session.session_id).task.original_user_text == goal


def test_parent_receives_report_without_worker_messages_or_read_progress(runtime_factory):
    rt = runtime_factory([
        delegate("Locate the bug in app.py"),
        call("read", "read_file", path="app.py", start_line=1, end_line=2),
        ModelReply(text="app.py:2 subtracts instead of adding.", tokens=10),
        ModelReply(text="Worker identified app.py:2 as the problem.", tokens=10),
    ])
    result = run(rt)
    assert result.status == "completed", result.text
    assert rt.session.task.model_calls == 4
    assert rt.session.task.tool_calls == 2
    assert rt.session.task.read_progress == {}
    assert rt.session.task.todos == []
    assert "app.py:2 subtracts" in str(tool_results(rt.session.messages))
    assert all(m.get("tool_call_id") != "read" for m in rt.session.messages)
    assert "total_lines" not in str(rt.session.messages)


def test_worker_denies_hallucinated_parent_tools_and_out_of_scope_patch(runtime_factory, repo):
    async def inspect_tools(_messages, tools, _delta):
        names = {tool["function"]["name"] for tool in tools}
        assert not {"task", "todo_advance", "run_tests", "bash",
                    "propose_worker_patches", "read_worker_result"} & names
        return ModelReply(calls=[
            ToolCall(id="nested", name="task",
                     arguments=json.dumps({"tasks": [job("Nested agent")]})),
            ToolCall(id="todo", name="todo_write",
                     arguments=json.dumps({"steps": ["Do work"]})),
            ToolCall(id="shell", name="bash",
                     arguments=json.dumps({"command": "echo hello", "cwd": "."})),
            ToolCall(id="tests", name="run_tests", arguments="{}"),
            ToolCall(id="outside", name="write_file",
                     arguments=json.dumps({"path": "outside.py", "content": "x = 1",
                                           "rationale": "Outside worker scope"})),
        ], tokens=10)

    async def check_denials(messages, _tools, _delta):
        results = tool_results(messages)
        assert len(results) == 5
        assert all(not item["success"] for item in results)
        return ModelReply(text="Requested actions were denied.", tokens=10)

    rt = runtime_factory([
        delegate("Check permitted tools", "app.py"),
        inspect_tools,
        check_denials,
        ModelReply(text="Finished the investigation."),
    ], allow_shell=True)
    assert run(rt).status == "completed"
    stored = rt.session.task.worker_batches[-1].workers[0]
    assert stored.candidate is None
    assert rt.session.task.patch is None
    assert rt.session.task.test is None
    assert rt.session.shell_requests == {}
    assert rt.session.task.todos == []
    assert not (repo / "outside.py").exists()


def test_readonly_parent_policy_blocks_worker_patch(runtime_factory, repo):
    rt = runtime_factory([
        delegate("Inspect app.py"),
        call("attempt", "write_file", path="app.py", content="x = 1", rationale="edit"),
        ModelReply(text="The patch was blocked."),
        ModelReply(text="No changes were made."),
    ], permission="read-only")
    before = (repo / "app.py").read_bytes()
    assert run(rt).status == "completed"
    assert rt.session.task.patch is None
    assert rt.session.task.worker_batches[-1].workers[0].candidate is None
    assert tool_results(rt.provider.requests[2][0])[0]["success"] is False
    assert (repo / "app.py").read_bytes() == before


def test_worker_candidates_install_one_formal_patch_after_combining(runtime_factory, repo):
    async def propose_by_assignment(messages, _tools, _delta):
        number = 1 if "Write first.py" in str(messages) else 2
        filename = "first.py" if number == 1 else "second.py"
        staged = call(filename, "write_file", path=filename, content=f"x = {number}\n",
                      rationale=f"Create {filename}")
        return submit_worker_changes(staged)

    async def combine(_messages, _tools, _delta):
        workers = rt.session.task.worker_batches[-1].workers
        assert rt.session.task.patch is None
        assert {w.candidate.changes[0].path for w in workers} == {"first.py", "second.py"}
        assert not (repo / "first.py").exists()
        assert not (repo / "second.py").exists()
        return ModelReply(calls=[
            ToolCall(id="merge", name="propose_worker_patches", arguments=json.dumps(
                {"worker_ids": [w.worker_id for w in workers]})),
            ToolCall(id="deferred", name="write_file", arguments=json.dumps(
                {"path": "extra.py", "content": "x = 3", "rationale": "Should be deferred"})),
        ], tokens=10)

    rt = runtime_factory([
        call("delegate", "task", tasks=[job("Write first.py", "first.py"),
                                        job("Write second.py", "second.py")]),
        propose_by_assignment, propose_by_assignment,
        combine,
    ], edit_mode="direct")
    result = run(rt)
    assert result.status == "approval_required", result.text
    assert result.patch_id == rt.session.task.patch.patch_id
    assert {c.path for c in rt.session.task.patch.changes} == {"first.py", "second.py"}
    assert rt.session.task.resume_after_patch_approval
    assert not (repo / "first.py").exists()
    assert not (repo / "second.py").exists()
    deferred = next(m for m in rt.session.messages if m.get("tool_call_id") == "deferred")
    assert json.loads(deferred["content"])["success"] is False

    asyncio.run(rt.approve(result.patch_id))
    assert (repo / "first.py").read_text() == "x = 1\n"
    assert (repo / "second.py").read_text() == "x = 2\n"
    assert not (repo / "extra.py").exists()
    assert len(rt.checkpoints()) == 1


def test_worker_stages_multiple_edits_and_submits_only_after_covering_required_files(runtime_factory, repo):
    original = (repo / "app.py").read_bytes()

    async def finish_repair(messages, _tools, _delta):
        staged, premature, read = tool_results(messages)
        assert staged["data"]["staged_files"] == ["app.py"]
        assert staged["data"]["missing_required_files"] == ["other.py"]
        assert not premature["success"]
        assert "other.py" in premature["error"]
        assert "return a + b" in read["data"]["content"]
        assert (repo / "app.py").read_bytes() == original
        assert not (repo / "other.py").exists()
        final_edit = call("edit_again", "edit_file", path="app.py", old_text="return a + b",
                          new_text="return a + b + 1", rationale="Refine the existing draft")
        other = call("stage_other", "write_file", path="other.py", content="fixed = True\n",
                     rationale="Repair the second file")
        return submit_worker_changes(ModelReply(calls=[*final_edit.calls, *other.calls], tokens=10))

    async def scenario():
        rt = runtime_factory([
            call("stage_app", "edit_file", path="app.py", old_text="return a - b",
                 new_text="return a + b", rationale="Begin the repair"),
            call("early_submit", "submit_worker_patch", rationale="Try to finish with one file"),
            call("read_draft", "read_file", path="app.py"),
            finish_repair,
        ], edit_mode="direct")
        assignment = job("Repair both files", "app.py", "other.py", "optional.py")
        assignment["required_files"] = ["app.py", "other.py"]
        result = await execute(rt, "task", tasks=[assignment])
        assert result.success
        worker = rt.session.task.worker_batches[0].workers[0]
        assert worker.status == "completed"
        assert {change.path: change.content for change in worker.candidate.changes} == {
            "app.py": original.decode("utf-8").replace("return a - b", "return a + b + 1"),
            "other.py": "fixed = True\n",
        }
        assert rt.session.task.patch is None
        assert (repo / "app.py").read_bytes() == original
        assert not (repo / "other.py").exists()
        assert not (repo / "optional.py").exists()

        adopted = await execute(rt, "propose_worker_patches", worker_ids=[worker.worker_id])
        assert adopted.success
        assert (repo / "app.py").read_bytes() == original
        await rt.approve(adopted.data["patch_id"])
        assert "return a + b + 1" in (repo / "app.py").read_text(encoding="utf-8")
        assert (repo / "other.py").read_text(encoding="utf-8") == "fixed = True\n"

    asyncio.run(scenario())


def test_worker_rejects_same_turn_submission_after_a_failed_edit(runtime_factory, repo):
    stage = call("stage", "write_file", path="app.py", content="x = 1\n", rationale="Fix app")
    failed = call("outside", "write_file", path="outside.py", content="x = 2\n", rationale="Out of scope")
    attempt = submit_worker_changes(ModelReply(calls=[*stage.calls, *failed.calls], tokens=10))

    async def submit_after_review(messages, _tools, _delta):
        staged, denied, rejected = tool_results(messages)
        assert staged["success"]
        assert not denied["success"]
        assert not rejected["success"]
        assert "draft edit in this reply failed" in rejected["error"]
        return call("reviewed", "submit_worker_patch", rationale="Submit the in-scope fix")

    rt = runtime_factory([attempt, submit_after_review])
    result = asyncio.run(execute(rt, "task", tasks=[job("Repair app.py", "app.py")]))
    assert result.success
    worker = rt.session.task.worker_batches[0].workers[0]
    assert worker.status == "completed"
    assert [change.path for change in worker.candidate.changes] == ["app.py"]
    assert not (repo / "outside.py").exists()


def test_worker_rejects_stale_draft_and_requires_successful_submission(runtime_factory, repo):
    async def concurrent_change(_messages, _tools, _delta):
        (repo / "app.py").write_text("x = 2\n", encoding="utf-8")
        return call("submit", "submit_worker_patch", rationale="Finish the repair")

    async def report_blocker(messages, _tools, _delta):
        rejected = tool_results(messages)[-1]
        assert not rejected["success"]
        assert "source changed at app.py" in rejected["error"]
        return ModelReply(text="The source file changed before submission.", tokens=10)

    rt = runtime_factory([
        call("stage", "write_file", path="app.py", content="x = 1\n", rationale="Begin repair"),
        concurrent_change,
        report_blocker,
    ])
    result = asyncio.run(execute(rt, "task", tasks=[job("Repair app.py", "app.py")]))
    assert result.success
    worker = rt.session.task.worker_batches[0].workers[0]
    assert worker.status == "failed"
    assert "without submitting" in worker.error
    assert worker.candidate is None
    assert (repo / "app.py").read_text(encoding="utf-8") == "x = 2\n"


def test_worker_patch_combination_rejects_conflicting_or_stale_candidates(runtime_factory, repo):
    async def scenario():
        rt = runtime_factory([
            submit_worker_changes(call("one", "write_file", path="app.py", content="x = 1\n", rationale="first")),
            submit_worker_changes(call("two", "write_file", path="app.py", content="x = 2\n", rationale="second")),
        ])
        rt.settings.worker_max_concurrency = 1
        # Separate batches can propose conflicting replacements for the same path.
        for label in ("One version", "Another version"):
            result = await execute(rt, "task", tasks=[job(label, "app.py")])
            assert result.success, result
        workers = [batch.workers[0] for batch in rt.session.task.worker_batches]
        conflict = await execute(rt, "propose_worker_patches",
                                 worker_ids=[w.worker_id for w in workers])
        assert not conflict.success
        assert "app.py" in conflict.model_dump_json()
        assert rt.session.task.patch is None
        assert (repo / "app.py").read_text() == "def add(a, b):\n    return a - b\n"

        (repo / "app.py").write_text("x = 10\n", encoding="utf-8")
        stale = await execute(rt, "propose_worker_patches", worker_ids=[workers[0].worker_id])
        assert not stale.success
        assert "app.py" in stale.model_dump_json()
        assert rt.session.task.patch is None
        assert (repo / "app.py").read_text() == "x = 10\n"

    asyncio.run(scenario())


def test_old_single_prompt_is_rejected_without_starting_a_worker(runtime_factory):
    rt = runtime_factory([])
    result = asyncio.run(execute(rt, "task", prompt="Old protocol"))
    assert result.success is False
    assert rt.session.task.worker_batches == []
    assert rt.provider.requests == []


def test_disabled_workers_are_not_registered(repo, tmp_path):
    rt = Runtime(repo, Settings(state_dir=tmp_path / "state", model="fake",
                                worker_enabled=False), provider=ScriptedProvider([]))
    try:
        assert "task" not in rt.registry.tools
        assert "propose_worker_patches" not in rt.registry.tools
    finally:
        asyncio.run(rt.close())


def test_workers_share_the_model_budget(runtime_factory):
    rt = runtime_factory([
        call("delegate", "task", tasks=[job("First inspection"), job("Second inspection"),
                                        job("Third inspection")]),
        ModelReply(text="The first report.", tokens=10),
        ModelReply(text="The second report.", tokens=10),
        ModelReply(text="Parent would continue here.", tokens=10),
    ])
    rt.settings.max_model_calls = 5
    result = run(rt)
    assert result.status != "completed"
    assert 1 <= sum(w.model_calls for w in rt.session.task.worker_batches[-1].workers) <= 2
    assert rt.session.task.model_calls <= 5
    assert len(rt.provider.requests) <= 5


def test_worker_retries_raw_read_timeout_within_shared_budget(runtime_factory):
    events = []
    rt = runtime_factory([
        delegate("Inspect app.py"),
        httpx.ReadTimeout("interrupted read"),
        ModelReply(text="Worker recovered.", tokens=10),
        ModelReply(text="Main received the report.", tokens=10),
    ], listener=events.append)

    assert run(rt).status == "completed"
    worker = rt.session.task.worker_batches[0].workers[0]
    assert worker.status == "completed" and worker.model_calls == 2
    assert worker.report == "Worker recovered."
    assert rt.session.task.model_calls == 4
    assert not worker.usage_known and not rt.session.task.usage_known
    assert any(event.kind == "ModelRetry" and event.agent == "Worker"
               and event.data["error_type"] == "ReadTimeout" for event in events)


def test_worker_failure_prevents_completion_until_handled(runtime_factory):
    async def resolve(_messages, _tools, _delta):
        worker = rt.session.task.worker_batches[-1].workers[0]
        return call("resolve", "resolve_worker_failure", worker_id=worker.worker_id,
                    evidence="Main checked app.py's implementation directly.")

    rt = runtime_factory([
        delegate("Inspect app.py"),
        ModelReply(text=""),
        ModelReply(text="I tried to finish before handling the failed Worker."),
        call("read", "read_file", path="app.py"),
        resolve,
        ModelReply(text="I checked app.py directly."),
    ])
    result = run(rt)
    assert result.status == "paused", result.text
    worker = rt.session.task.worker_batches[-1].workers[0]
    assert worker.status == "failed"
    assert "empty" in worker.error.lower()
    assert not worker.resolution
    resumed = asyncio.run(rt.run(rt.session.task.goal, resume=True))
    assert resumed.status == "completed", resumed.text
    assert "checked app.py" in rt.session.task.worker_batches[-1].workers[0].resolution


def test_worker_memory_uses_own_scope_and_does_not_change_parent_selection(runtime_factory):
    rt = runtime_factory([
        ModelReply(text="[]"),
        delegate("Find pytest test conventions"),
        ModelReply(text="[1]"),
        ModelReply(text="Project guidance found."),
        ModelReply(text="Worker reported the conventions."),
    ])
    valid = rt.memory_store.add(scope="project", repo_id=rt.memory_repo_id,
                                kind="project", key="pytest-test-convention",
                                content="Use pytest test conventions in this repository.")
    foreign = rt.memory_store.add(scope="project", repo_id="f" * 24,
                                  kind="project", key="pytest-foreign-convention",
                                  content="Use pytest but only for a foreign repository.")
    assert run(rt, "Investigate the current module").status == "completed"
    assert rt.session.task.recalled_memory_ids == []
    worker_selection = rt.provider.requests[2][0]
    assert "Find pytest test conventions" in str(worker_selection)
    assert "pytest-foreign-convention" not in str(worker_selection)
    child_request = rt.provider.requests[3][0]
    assert valid.id in str(child_request)
    assert foreign.id not in str(child_request)
    saved = rt.store.load(rt.session.session_id)
    assert saved.task.worker_batches[-1].workers[0].recalled_memory_ids == [valid.id]


def test_worker_can_return_empty_after_markdown_selection(runtime_factory):
    rt = runtime_factory([
        ModelReply(text="[]", tokens=3),
        delegate("Find pytest timeout"),
        ModelReply(text="[]", tokens=3),
        ModelReply(text="No stored timeout."),
        ModelReply(text="Worker reported the result."),
    ])
    memory = rt.memory_store.add(scope="project", repo_id=rt.memory_repo_id,
                                 kind="project", key="tests", content="Use pytest.")
    assert run(rt, "Investigate the current module").status == "completed"
    assert memory.id not in str(rt.provider.requests[3][0])
    saved = rt.store.load(rt.session.session_id)
    worker = saved.task.worker_batches[-1].workers[0]
    assert worker.recalled_memory_ids == []
    assert worker.model_calls == 2


def test_worker_report_is_bounded_when_returned_and_persisted(runtime_factory):
    report = "Worker found the call site. " + "X" * 2000
    rt = runtime_factory([
        delegate("Find the call site"),
        ModelReply(text=report, tokens=10),
        ModelReply(text="The call site was found.", tokens=10),
    ])
    rt.settings.worker_max_result_chars = 200
    assert run(rt).status == "completed"
    saved = rt.store.load(rt.session.session_id).task.worker_batches[-1].workers[0]
    assert saved.report.startswith("Worker found the call site.")
    assert len(saved.report) <= 250
    assert "X" * 251 not in str(tool_results(rt.session.messages))


def test_worker_timeout_preserves_sibling_report_and_can_retry_after_reload(runtime_factory, repo):
    async def deadline(messages, _tools, _delta):
        if "Slow inspection" in str(messages):
            await asyncio.sleep(1)
        return ModelReply(text="The fast inspection found a result.", tokens=10)

    async def reuse_and_retry(messages, _tools, _delta):
        assert "The fast inspection found a result." in str(messages)
        return call("retry", "retry_workers", worker_ids=[slow_id])

    events = []
    rt = runtime_factory([
        call("delegate", "task", tasks=[job("Fast inspection"), job("Slow inspection")]),
        deadline, deadline,
        ModelReply(text="Still waiting for the other result."),
    ], listener=events.append)
    rt.settings.worker_timeout_seconds = 0.05
    initial = run(rt)
    assert initial.status == "paused", initial.text
    fast, slow = rt.session.task.worker_batches[-1].workers
    assert fast.status == "completed"
    assert slow.status == "timed_out"
    assert any(e.kind == "WorkerFailed" and e.data["worker_id"] == slow.worker_id for e in events)
    assert "The fast inspection" in str(tool_results(rt.session.messages))
    fast_id, slow_id = fast.worker_id, slow.worker_id
    settings = rt.settings.model_copy(update={"worker_timeout_seconds": 1.0})
    asyncio.run(rt.close())
    restored = Runtime(repo, settings, session_id=initial.session_id, provider=ScriptedProvider([
        reuse_and_retry,
        ModelReply(text="Only the slow job needed another attempt."),
        ModelReply(text="Both inspections are available."),
    ]))
    try:
        result = asyncio.run(restored.run("Investigate app.py", resume=True))
        assert result.status == "completed", result.text
        fast, slow = restored.session.task.worker_batches[-1].workers
        assert (fast.worker_id, slow.worker_id) == (fast_id, slow_id)
        assert fast.report == "The fast inspection found a result."
        assert slow.report == "Only the slow job needed another attempt."
        assert "Fast inspection" not in str(restored.provider.requests[1][0])
    finally:
        asyncio.run(restored.close())


def test_cancelling_parent_preserves_finished_worker_and_stops_running_worker(runtime_factory):
    async def scenario():
        slow_started = asyncio.Event()
        slow_stopped = asyncio.Event()

        async def worker_turn(messages, _tools, _delta):
            if "Fast report" in str(messages):
                return ModelReply(text="Fast report finished.", tokens=10)
            slow_started.set()
            try:
                await asyncio.Future()
            finally:
                slow_stopped.set()

        rt = runtime_factory([
            call("delegate", "task", tasks=[job("Fast report"), job("Slow report")]),
            worker_turn, worker_turn,
        ])
        rt.settings.worker_max_concurrency = 1
        task = asyncio.create_task(rt.run("Review two modules"))
        try:
            await asyncio.wait_for(slow_started.wait(), 2)
        finally:
            task.cancel()
            result = await task
        assert result.status == "cancelled", result.text
        assert slow_stopped.is_set()
        saved = rt.store.load(rt.session.session_id)
        fast, slow = saved.task.worker_batches[-1].workers
        assert fast.status == "completed"
        assert fast.report == "Fast report finished."
        assert slow.status in {"cancelled", "interrupted"}

    asyncio.run(scenario())


def test_loading_interrupted_batch_repairs_the_call_without_replaying_it(runtime_factory, repo):
    rt = runtime_factory()
    finished = WorkerRecord(label="First", prompt="Inspect one module", status="completed",
                            report="First module checked.")
    running = WorkerRecord(label="Second", prompt="Inspect another module", status="running")
    rt.session.task.status = "running"
    rt.session.task.worker_batches.append(WorkerBatch(workers=[finished, running]))
    rt.session.messages.append({"role": "assistant", "content": None, "tool_calls": [
        {"id": "interrupted-batch", "type": "function", "function": {"name": "task", "arguments": "{}"}},
    ]})
    asyncio.run(rt.close())

    restored = Runtime(repo, rt.settings, session_id=rt.session.session_id, provider=ScriptedProvider([]))
    try:
        assert restored.session.task.status == "cancelled"
        first, second = restored.session.task.worker_batches[0].workers
        assert first.report == "First module checked." and first.status == "completed"
        assert second.worker_id == running.worker_id and second.status == "interrupted"
        repaired = restored.session.messages[-1]
        assert repaired["tool_call_id"] == "interrupted-batch"
        assert not json.loads(repaired["content"])["success"]
        assert not restored.provider.requests
    finally:
        asyncio.run(restored.close())


def test_worker_compacts_large_tool_results_and_uses_own_archive(runtime_factory, repo):
    (repo / "large.py").write_text(
        "\n".join(f"def handler_{i}(): " + "X" * 100 for i in range(450)) + "\n",
        encoding="utf-8",
    )
    events = []
    evidence_id = None

    async def request_archive(messages, tools, _delta):
        nonlocal evidence_id
        marker = re.search(r"\[Archived tool output: (out_[0-9a-f]{32})\]",
                           str(messages[-1]["content"]))
        assert marker
        evidence_id = marker.group(1)
        assert "read_tool_output" in {t["function"]["name"] for t in tools}
        return call("restore", "read_tool_output", output_id=evidence_id, start=2000, limit=350)

    async def check_restored_result(messages, _tools, _delta):
        output = json.loads(messages[-1]["content"])
        assert output["success"] is True, output
        assert "def handler_" in output["data"]["content"]
        return ModelReply(text="large.py contains numbered handlers.", tokens=10)

    rt = runtime_factory([
        *[call(f"read{i}", "read_file", path="large.py", start_line=i * 80 + 1,
               end_line=(i + 1) * 80) for i in range(5)],
        request_archive,
        check_restored_result,
    ], listener=events.append)
    rt.settings.context_chars = 22000
    rt.settings.context_soft_limit = 6500
    result = asyncio.run(execute(rt, "task", tasks=[job("Investigate large.py")]))
    assert result.success, result
    assert any(e.kind == "WorkerContextCompacted" for e in events)
    assert rt.session.task.read_progress == {}
    assert "def handler_" not in str(rt.session.messages)
    assert evidence_id is not None
    with pytest.raises(ValueError, match="not found in this session"):
        ToolOutputArchive(rt.settings.state_dir, rt.session.session_id).read(evidence_id)
    worker = rt.session.task.worker_batches[-1].workers[0]
    assert worker.status == "completed", worker.error
    stored = asyncio.run(execute(rt, "read_worker_result", worker_id=worker.worker_id))
    assert stored.success, stored
    saved_result = json.loads(stored.data["content"])
    assert saved_result["report"] == "large.py contains numbered handlers."
    fingerprint = hashlib.sha256((repo / "large.py").read_bytes()).hexdigest()
    assert saved_result["evidence"]["large.py"]["content_sha256"] == fingerprint
    saved = rt.store.load(rt.session.session_id).task.worker_batches[-1].workers[0]
    assert saved.evidence["large.py"].ranges == [[1, 400]]


def test_missing_tool_output_id_is_actionable_without_private_path(tmp_path):
    archive = ToolOutputArchive(tmp_path, "session_test")
    with pytest.raises(ValueError, match="Use only an output_id") as raised:
        archive.read("out_" + "a" * 32)
    assert str(tmp_path) not in str(raised.value)


def test_worker_turn_cap_does_not_force_a_summary_or_mark_success(runtime_factory):
    async def cap_turn(_messages, tools, _delta):
        assert "search_code" in {tool["function"]["name"] for tool in tools}
        return call("find", "search_code", query="def add", limit=2)

    rt = runtime_factory([
        delegate("Inspect app.py"),
        call("read", "read_file", path="app.py", start_line=1, end_line=2),
        cap_turn,
        ModelReply(text="The Worker has not delivered a report.", tokens=10),
    ])
    rt.settings.worker_max_turns = 2
    assert run(rt).status == "paused"
    worker = rt.session.task.worker_batches[-1].workers[0]
    assert worker.status == "failed"
    assert "turn limit" in worker.error.lower()
    assert rt.session.task.model_calls == 4
    assert rt.session.task.tool_calls == 3


def test_main_report_only_when_tool_schemas_exceed_context(runtime_factory):
    events = []
    rt = runtime_factory([ModelReply(text="From available evidence: not inspected yet.")],
                         listener=events.append)
    old = rt.registry.tools["read_file"]
    rt.registry.tools["read_file"] = replace(old, description=old.description + "X" * 72000)
    result = run(rt, goal="Summarize only what can be verified without new tools")
    assert result.status == "completed", result.text
    assert rt.provider.requests[0][1] == []
    assert any(event.kind == "AgentContextReportOnly" for event in events)


def test_main_report_only_rejects_unexpected_tool_calls(runtime_factory):
    rt = runtime_factory([call("bad", "read_file", path="app.py")])
    old = rt.registry.tools["read_file"]
    rt.registry.tools["read_file"] = replace(old, description=old.description + "X" * 72000)
    result = run(rt, goal="Summarize existing evidence")
    assert result.status == "failed"
    assert "report-only" in result.text
    assert rt.session.task.tool_calls == 0
    assert rt.session.task.read_progress == {}


def test_cli_displays_main_context_fallback_without_source_contents():
    out = io.StringIO()
    renderer = Renderer(Console(file=out, force_terminal=False, force_jupyter=False))
    renderer.event(Event(kind="AgentContextReportOnly", session_id="test",
                         agent="Coding", data={"context_with_tools": 40000,
                                               "configured_limit": 30000}))
    assert "Context budget" in out.getvalue()
    assert "40000" not in out.getvalue()
