"""Deterministic benchmark-harness tests, NOT live Qwen task-success results."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from conftest import ScriptedProvider, submit_worker_changes
from repopilot.config import Settings
from repopilot.core.models import ModelReply, ToolCall
from repopilot.core.runtime import Runtime
from repopilot.evaluation.worker_runner import _strategy_summaries, _summary, load_suite, run_worker_eval


def fixture_suite(tmp_path: Path):
    root = tmp_path / "suite"
    source = root / "repos" / "add_one" / "src" / "math_ops.py"
    source.parent.mkdir(parents=True)
    source.write_text("def add_one(value):\n    return value - 1\n", encoding="utf-8")
    heldout = root / "hidden_tests" / "test_math.py"
    heldout.parent.mkdir(parents=True)
    heldout.write_text("from math_ops import add_one\n"
                       "def test_example():\n    assert add_one(7) == 8\n", encoding="utf-8")
    suite = root / "suite.json"
    suite.write_text(json.dumps({"version": 1, "tasks": [{
        "task_id": "add_one", "repository": "repos/add_one",
        "goal": "Fix math_ops.add_one to return one more than its input.",
        "relevant_files": ["src/math_ops.py"],
        "allowed_changed_files": ["src/math_ops.py"],
        "hidden_tests": "hidden_tests/test_math.py",
    }]}), encoding="utf-8")
    return suite, source


def tool(call_id, name, **kwargs):
    return ModelReply(calls=[ToolCall(id=call_id, name=name,
                                      arguments=json.dumps(kwargs))], tokens=12)


def mock_runtime_factory(workspace, settings, strategy, task, run):
    if strategy == "single":
        responses = [tool("single_patch", "write_file", path="src/math_ops.py",
                          content="def add_one(value):\n    return value + 1\n", rationale="fix")]
    else:
        inspection_started = asyncio.Event()

        async def fix(messages, tools, on_delta):
            if strategy == "worker_parallel":
                await asyncio.wait_for(inspection_started.wait(), timeout=2)
            staged = tool("worker_patch", "write_file", path="src/math_ops.py",
                          content="def add_one(value):\n    return value + 1\n", rationale="fix")
            return submit_worker_changes(staged)

        async def inspect(messages, tools, on_delta):
            inspection_started.set()
            return ModelReply(text="Cover negative integer inputs.", tokens=7)

        async def adopt(messages, tools, on_delta):
            ids = [worker.worker_id for batch in runtime.session.task.worker_batches
                   for worker in batch.workers if worker.candidate]
            assert len(ids) == 1
            return tool("adopt_patch", "propose_worker_patches", worker_ids=ids)

        responses = [
            tool("dispatch", "task", tasks=[
                {"label": "Fix code", "prompt": "Fix add_one in src/math_ops.py.",
                 "write_files": ["src/math_ops.py"]},
                {"label": "Review edge cases", "prompt": "Find edge cases for add_one.",
                 "write_files": []},
            ]),
            fix, inspect, adopt,
            ModelReply(text="Main confirmed the approved change.", tokens=12),
        ]
    runtime = Runtime(workspace, settings, provider=ScriptedProvider(responses),
                      mode="single", trust_tests=True, allow_shell=False)
    return runtime


def run_benchmark(suite, output, strategies=("single", "worker_sequential"), factory=mock_runtime_factory):
    settings = Settings(model="scripted-not-qwen", state_dir=output.parent / "normal_state")
    return asyncio.run(run_worker_eval(
        suite_path=suite, output=output, settings=settings,
        strategies=strategies, approve_patches=True, trust_tests=True,
        runtime_factory=factory))


def test_offline_fixture_is_held_out_and_valid(tmp_path):
    suite, source = fixture_suite(tmp_path)
    definition, resources = load_suite(suite)
    assert len(definition.tasks) == 1
    assert resources[0][1].parent.name == "hidden_tests"
    assert not resources[0][1].is_relative_to(resources[0][0])
    assert "value - 1" in source.read_text()


def test_rejects_bad_paths_and_same_repo_hidden_tests(tmp_path):
    suite, _ = fixture_suite(tmp_path)
    obj = json.loads(suite.read_text())
    for filename in ("../outside.py", "C:\\secrets.py"):
        data = json.loads(suite.read_text())
        data["tasks"][0]["hidden_tests"] = filename
        suite.write_text(json.dumps(data))
        with pytest.raises((PermissionError, ValueError)):
            load_suite(suite)
    obj["tasks"][0]["hidden_tests"] = "repos/add_one/src/math_ops.py"
    suite.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="outside"):
        load_suite(suite)


def test_explicit_both_permissions_required_and_no_outputs(tmp_path):
    suite, _ = fixture_suite(tmp_path)
    for flags in ({}, {"approve_patches": True}, {"trust_tests": True}):
        out = tmp_path / ("missing_" + str(len(list(tmp_path.iterdir()))))
        with pytest.raises(PermissionError, match="--approve-patches"):
            asyncio.run(run_worker_eval(suite_path=suite, output=out,
                settings=Settings(model="test"), runtime_factory=mock_runtime_factory, **flags))
        assert not out.exists()


def test_paired_eval_uses_clean_copies_and_hidden_test_scoring(tmp_path):
    suite, source = fixture_suite(tmp_path)
    out = tmp_path / "results"
    report = run_benchmark(suite, out)
    assert report["records_count"] == 2
    assert report["summary"]["single"]["task_success_rate"] == 1.0
    assert report["summary"]["worker_sequential"]["task_success_rate"] == 1.0
    assert report["summary"]["single"]["delegation_rate"] == 0.0
    assert report["summary"]["worker_sequential"]["delegation_rate"] == 1.0
    assert report["summary"]["worker_sequential"]["worker_completion_rate"] == 1.0
    assert report["summary"]["single"]["mean_parent_peak_context_chars"] > 0
    assert report["summary"]["worker_sequential"]["mean_worker_peak_context_chars"] > 0
    assert (out / "summary.json").exists()
    assert (out / "records.json").exists()
    assert "Paired cost relative to single" in (out / "report.md").read_text(encoding="utf-8")
    assert "value - 1" in source.read_text()  # original repository was never modified
    for strategy in ("single", "worker_sequential"):
        copy = out / "repositories" / "add_one" / "run_1" / strategy / "src" / "math_ops.py"
        assert "value + 1" in copy.read_text()
        test = out / "test_outputs" / "add_one" / "run_1" / f"{strategy}.json"
        assert json.loads(test.read_text())["passed"]
    assert not list((out / "repositories").rglob("test_math.py"))


def test_no_false_success_if_model_only_says_done(tmp_path):
    suite, _ = fixture_suite(tmp_path)
    def factory(workspace, settings, strategy, task, run):
        return Runtime(workspace, settings, provider=ScriptedProvider([
            ModelReply(text="Claim: fixed", tokens=5)]), trust_tests=True, allow_shell=False)
    out = tmp_path / "no_patch"
    report = run_benchmark(suite, out, strategies=("worker_parallel",), factory=factory)
    assert report["summary"]["worker_parallel"]["task_success_rate"] == 0
    rec = json.loads((out / "records.json").read_text())[0]
    assert rec["workflow_completed"]
    assert not rec["hidden_tests_passed"]


def test_disallowed_patch_is_never_approved(tmp_path):
    suite, source = fixture_suite(tmp_path)
    def factory(workspace, settings, strategy, task, run):
        return Runtime(workspace, settings, provider=ScriptedProvider([
            tool("bad", "write_file", path="src/evil.py", content="evil=True\n", rationale="oops")]),
            trust_tests=True, allow_shell=False)
    out = tmp_path / "blocked"
    report = run_benchmark(suite, out, strategies=("single",), factory=factory)
    rec = json.loads((out / "records.json").read_text())[0]
    assert rec["blocked_patch"] and rec["approved_patches"] == 0
    assert not rec["success"]
    assert not list((out / "repositories").rglob("evil.py"))
    assert "value - 1" in source.read_text()


def test_rejects_reused_output_and_bad_strategy(tmp_path):
    suite, _ = fixture_suite(tmp_path)
    out = tmp_path / "run"
    run_benchmark(suite, out)
    with pytest.raises(FileExistsError):
        run_benchmark(suite, out)
    with pytest.raises(ValueError, match="strategies"):
        run_benchmark(suite, tmp_path / "bad", strategies=("single", "single"))


def test_summary_unknown_token_usage_not_treated_as_zero():
    rows = [{"success":False, "hidden_tests_passed":False,"workflow_completed":True,
             "located":False,"worker_started":0,"worker_completed":0,"worker_failed":0,
             "worker_patch_proposals":0, "peak_worker_concurrency":0,
             "model_calls":1,"tool_calls":0,"tokens":None,"latency_seconds":0.3,
             "parent_peak_context_chars":100,"worker_peak_context_chars":None,
             "disallowed_changes":[], "hidden_test_timed_out":False}]
    summary = _summary(rows)
    assert summary["mean_tokens"] is None
    assert summary["task_success_rate"] == 0
    assert summary["latency_p50_seconds"] == 0.3

    run = dict(rows[0], scorable=True, task_id="add_one")
    paired = _strategy_summaries([
        dict(run, run=1, strategy="single", tokens=100, latency_seconds=0.4),
        dict(run, run=1, strategy="worker_auto", tokens=200, latency_seconds=0.2),
        dict(run, run=2, strategy="single", tokens=900, latency_seconds=0.6),
        dict(run, run=2, strategy="worker_auto", tokens=None, latency_seconds=0.3),
    ], ("single", "worker_auto"))["worker_auto"]
    assert paired["paired_token_runs"] == 1
    assert paired["token_ratio_vs_single"] == 2.0
    assert paired["paired_latency_runs"] == 2
    assert paired["latency_ratio_vs_single"] == 0.5


def test_worker_arms_use_the_same_pool_and_measure_overlap(tmp_path):
    suite, source = fixture_suite(tmp_path)
    runtimes = []
    def factory(workspace, settings, strategy, task, run):
        rt = mock_runtime_factory(workspace, settings, strategy, task, run)
        runtimes.append(rt)
        return rt
    out = tmp_path / "forced"
    report = run_benchmark(suite, out, strategies=("single", "worker_sequential", "worker_parallel"),
                           factory=factory)
    assert report["records_count"] == 3
    for strategy, peak in (("worker_sequential", 1), ("worker_parallel", 2)):
        worker = report["summary"][strategy]
        assert worker["mean_peak_worker_concurrency"] == peak
        assert worker["delegation_rate"] == worker["delegation_compliance_rate"] == 1.0
        assert worker["task_success_rate"] == worker["code_success_rate"] == 1.0
    assert any("task(tasks=[...])" in str(m)
               for rt in runtimes for m in rt.session.messages if m["role"] == "user")
    assert "worker_parallel" in (out / "report.md").read_text(encoding="utf-8")
    assert "value - 1" in source.read_text(encoding="utf-8")


@pytest.mark.parametrize("strategy, compliant, success", [
    ("worker_parallel", False, False), ("worker_auto", None, True),
])
def test_direct_repair_counts_as_success_only_in_unforced_arms(tmp_path, strategy, compliant, success):
    suite, _ = fixture_suite(tmp_path)
    def direct_patch_factory(workspace, settings, strategy, task, run):
        # The model fixes the bug directly despite the forced instruction.
        return Runtime(workspace, settings, provider=ScriptedProvider([
            tool("patch_without_task", "write_file", path="src/math_ops.py",
                 content="def add_one(value):\n    return value + 1\n", rationale="fix")
        ]), mode="single", trust_tests=True, allow_shell=False)
    out = tmp_path / "noncompliant"
    report = run_benchmark(suite, out, strategies=(strategy,),
                           factory=direct_patch_factory)
    row = report["summary"][strategy]
    assert row["hidden_tests_pass_rate"] == row["code_success_rate"] == 1.0
    assert row["delegation_rate"] == 0.0
    assert row["task_success_rate"] == float(success)
    record = json.loads((out / "records.json").read_text(encoding="utf-8"))[0]
    assert record["delegation_compliant"] is compliant
    assert record["success"] is success and record["code_success"]


def test_worker_strategies_use_same_prompt():
    from repopilot.evaluation.worker_runner import _strategy_goal
    original = "Fix the repository bug without changing public APIs."
    assert _strategy_goal(original, "single") == original
    assert _strategy_goal(original, "worker_auto", [["a.py"], ["b.py"]]) == original
    forced = _strategy_goal(original, "worker_parallel")
    assert _strategy_goal(original, "worker_sequential") == forced
    assert original in forced
    assert "task(tasks=[...])" in forced
    assert "hidden_tests" not in forced
    scopes = [["a.py"], ["b.py", "c.py"]]
    scoped = _strategy_goal(original, "worker_parallel", scopes)
    assert _strategy_goal(original, "worker_sequential", scopes) == scoped
    assert json.dumps(scopes) in scoped
    assert "required_files" in scoped
    assert _strategy_goal(original, "single", scopes) == original
    investigation = _strategy_goal(original, "worker_parallel", scopes, kind="investigation")
    assert "submit its deliverable" in investigation
    assert _strategy_goal(original, "worker_sequential", scopes, kind="investigation") == investigation
    assert _strategy_goal(original, "single", scopes, kind="investigation") == original


@pytest.mark.parametrize("separate_repairs", [True, False])
def test_scoped_parallel_score_distinguishes_two_repairs_from_one_repair_and_review(tmp_path, separate_repairs):
    suite, source = fixture_suite(tmp_path)
    extra_path = "src/scale.py"
    (source.parent / "scale.py").write_text("def double(value):\n    return value\n")
    data = json.loads(suite.read_text())
    task = data["tasks"][0]
    paths = ["src/math_ops.py", extra_path]
    task["allowed_changed_files"] = task["relevant_files"] = paths
    task["parallel_scopes"] = [[path] for path in paths]
    suite.write_text(json.dumps(data))
    held_out = suite.parent / task["hidden_tests"]
    with held_out.open("a") as handle:
        handle.write("\nfrom scale import double\n\ndef test_double():\n    assert double(7) == 14\n")

    def factory(workspace, settings, strategy, task, run):
        second_started = asyncio.Event()
        changes = [
            {"path": paths[0], "content": "def add_one(value):\n    return value + 1\n"},
            {"path": paths[1], "content": "def double(value):\n    return value * 2\n"},
        ]

        async def first(_messages, _tools, _delta):
            await asyncio.wait_for(second_started.wait(), timeout=5)
            staged = tool("first", "generate_patch", rationale="First repair",
                          changes=changes[:1] if separate_repairs else changes)
            return submit_worker_changes(staged)

        async def second(_messages, _tools, _delta):
            second_started.set()
            if separate_repairs:
                staged = tool("second", "generate_patch", rationale="Second repair", changes=changes[1:])
                return submit_worker_changes(staged)
            return ModelReply(text="Reviewed the edge cases.", tokens=8)

        async def adopt(_messages, _tools, _delta):
            ids = [worker.worker_id for worker in runtime.session.task.worker_batches[0].workers
                   if worker.candidate]
            return tool("merge", "propose_worker_patches", worker_ids=ids)

        assignments = [[paths[0]], [paths[1]]] if separate_repairs else [paths, []]
        runtime = Runtime(workspace, settings, trust_tests=True, provider=ScriptedProvider([
            tool("dispatch", "task", tasks=[
                {"label": str(index), "prompt": "Inspect and repair assigned files.",
                 "write_files": files, "required_files": files}
                for index, files in enumerate(assignments)
            ]),
            first, second, adopt, ModelReply(text="Done.", tokens=8),
        ]))
        return runtime

    out = tmp_path / "scoped"
    report = run_benchmark(suite, out, strategies=("worker_parallel",), factory=factory)
    record = json.loads((out / "records.json").read_text(encoding="utf-8"))[0]
    assert record["code_success"]
    assert record["peak_worker_concurrency"] == 2
    assert record["first_patch_peak_repair_concurrency"] == (2 if separate_repairs else 1)
    assert record["delegation_compliant"] is separate_repairs
    assert record["success"] is separate_repairs
    assert report["by_task_profile"]["independent_modules"]["worker_parallel"]["code_success_rate"] == 1.0


def test_event_metrics_requires_adopted_candidate_in_first_patch():
    from repopilot.evaluation.worker_runner import _event_metrics
    identity = {"batch_id": "batch", "worker_id": "worker"}
    read_only = [
        {"kind": "WorkerStarted", "agent": "Worker", "data": identity},
        {"kind": "WorkerCompleted", "agent": "Worker", "data": identity},
        {"kind": "PatchGenerated", "agent": "Coding", "data": {"patch": {"patch_id": "first"}}},
    ]
    metrics, _ = _event_metrics(read_only, [])
    assert not metrics["first_patch_adopted_from_workers"]
    assert metrics["worker_patch_proposals"] == 0
    assert metrics["worker_completed"] == 1
    actual = read_only.copy()
    actual[1] = {"kind": "WorkerCompleted", "agent": "Worker",
                 "data": {**identity, "patch_proposed": True}}
    m2, _ = _event_metrics(actual, [])
    assert not m2["first_patch_adopted_from_workers"]
    actual.append({"kind": "WorkerPatchesProposed", "agent": "Coding",
                   "data": {"patch_id": "first", "worker_ids": ["worker"]}})
    m2, t2 = _event_metrics(actual, [])
    assert m2["first_patch_adopted_from_workers"]
    assert m2["worker_patch_proposals"] == 1
    assert any(e.get("patch_proposed") for e in t2)
    late = [read_only[2], *actual[:2], actual[3]]
    m3, _ = _event_metrics(late, [])
    assert not m3["first_patch_adopted_from_workers"]
