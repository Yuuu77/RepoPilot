"""Paired single-agent and WorkerPool benchmark on clean fixture copies.

Scoring is by held-out pytest, not by an agent's self-reported success.
Only evaluate trusted fixtures: subprocesses and copied workspaces are NOT OS sandboxes.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Callable, Literal

from pydantic import Field

from repopilot.config import Settings
from repopilot.core.models import StrictModel, TaskState
from repopilot.core.permissions import Policy
from repopilot.core.runtime import Runtime
from repopilot.tools.edit_tools import create_copy, manifest
from repopilot.tools.test_tools import run_process

FORCED_WORKER_STRATEGIES = ("worker_sequential", "worker_parallel")
WORKER_CONCURRENCY = {"worker_sequential": 1, "worker_parallel": 3, "worker_auto": 3}
DEFAULT_STRATEGIES = ("single", *FORCED_WORKER_STRATEGIES)
STRATEGIES = ("single", *WORKER_CONCURRENCY)

DELEGATION_POLICY = (
    "[RepoPilot Worker Eval]\n"
    "Before proposing a formal patch, use task(tasks=[...]) to run at least two "
    "independent jobs in one batch. Ask at least one worker for a repair candidate "
    "and give it the intended write_files. If the fix needs only one file, "
    "a second worker can independently inspect existing tests or edge cases. "
    "Use propose_worker_patches to adopt the validated repair candidate. "
    "After approval, verify the change and finish the original task.\n\n"
    "Original coding task:\n"
)


def _strategy_goal(goal: str, strategy: str, parallel_scopes: list[list[str]] | None = None,
                   *, kind: str = "fix") -> str:
    if strategy not in FORCED_WORKER_STRATEGIES:
        return goal
    if not parallel_scopes:
        return DELEGATION_POLICY + goal
    if kind != "fix":
        return (
            "[RepoPilot Worker Eval]\n"
            "Delegate the independent work in one task(tasks=[...]) batch, with one Worker per "
            "file group below. Use each group as both write_files and required_files and "
            "provide the corresponding acceptance conditions. Each Worker should submit its "
            "deliverable as a candidate patch. Adopt the candidates together with "
            "propose_worker_patches in the first formal proposal, then verify the result after approval.\n"
            "Independent file groups: " + json.dumps(parallel_scopes, ensure_ascii=False) + "\n\n"
            "Original task:\n" + goal
        )
    return (
        "[RepoPilot Worker Eval]\n"
        "Delegate the repair in one task(tasks=[...]) batch, with one repair Worker "
        "per file group listed below. Use each group as both write_files and required_files "
        "and pass it the corresponding acceptance conditions. Work in these groups can proceed "
        "independently. Adopt all completed repair candidates together with propose_worker_patches "
        "in the first formal proposal, then verify the result after approval.\n"
        "Independent file groups: " + json.dumps(parallel_scopes, ensure_ascii=False) + "\n\n"
        "Original coding task:\n" + goal
    )

MAX_APPROVALS = 5


class EvalTask(StrictModel):
    task_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,50}$")
    repository: str
    goal: str = Field(min_length=10, max_length=6000)
    kind: Literal["fix", "feature", "investigation", "tests"] = "fix"
    relevant_files: list[str] = Field(min_length=1)
    allowed_changed_files: list[str] = Field(min_length=1)
    hidden_tests: str
    parallel_scopes: list[list[str]] = Field(default_factory=list, max_length=8)


class EvalSuite(StrictModel):
    version: int = 1
    tasks: list[EvalTask] = Field(min_length=1, max_length=100)


def load_suite(path: Path) -> tuple[EvalSuite, list[tuple[Path, Path]]]:
    path = path.resolve(strict=True)
    resource_policy = Policy(path.parent)
    suite = EvalSuite.model_validate(json.loads(path.read_text(encoding="utf-8")))
    ids = [item.task_id for item in suite.tasks]
    if suite.version != 1 or len(ids) != len(set(ids)):
        raise ValueError("Expected suite version=1 and unique task IDs.")
    resources: list[tuple[Path, Path]] = []
    for task in suite.tasks:
        repo = resource_policy.path(task.repository)
        test = resource_policy.path(task.hidden_tests)
        if not repo.is_dir() or not test.is_file() or test.suffix != ".py":
            raise ValueError(f"{task.task_id}: missing repository or hidden Python test.")
        if test.is_relative_to(repo):
            raise ValueError(f"{task.task_id}: held-out tests must be outside the agent worktree.")
        fixture_policy = Policy(repo)
        for relative in set(task.relevant_files + task.allowed_changed_files):
            fixture_policy.path(relative)
        if task.parallel_scopes:
            paths = [p for scope in task.parallel_scopes for p in scope]
            if (len(task.parallel_scopes) < 2 or any(not scope for scope in task.parallel_scopes)
                    or len(paths) > 20 or len(paths) != len({p.casefold() for p in paths})
                    or set(paths) != set(task.allowed_changed_files)):
                raise ValueError(f"{task.task_id}: parallel_scopes must partition allowed_changed_files.")
        resources.append((repo, test))
    return suite, resources


def _summary(records: list[dict]) -> dict:
    eligible = [r for r in records if r.get("scorable", True)]
    def rate(field):
        return round(sum(bool(r[field]) for r in eligible) / len(eligible), 4) if eligible else None
    def mean(field):
        values = [r[field] for r in records if r.get(field) is not None]
        return round(statistics.mean(values), 2) if values else None
    def percentile(field, quantile):
        vals = sorted(r[field] for r in records if r[field] is not None)
        if not vals:
            return None
        position = quantile * (len(vals) - 1)
        low = int(position)
        return round(vals[low] + (vals[min(low + 1, len(vals)-1)] - vals[low]) * (position - low), 2)
    starts = sum(r["worker_started"] for r in records)
    completions = sum(r["worker_completed"] for r in records)
    delegated = [r["delegation_compliant"] for r in records
                 if r.get("delegation_compliant") is not None]
    return {"runs": len(records),
            "unavailable_runs": len(records) - len(eligible),
            "task_success_rate": rate("success"),
            "code_success_rate": (round(sum(bool(r.get("code_success", r["success"])) for r in eligible) / len(eligible), 4)
                                  if eligible else None),
            "delegation_compliance_rate": round(sum(delegated) / len(delegated), 4) if delegated else None,
            "hidden_tests_pass_rate": rate("hidden_tests_passed"),
            "workflow_completed_rate": rate("workflow_completed"),
            "localization_rate": rate("located"),
            "delegation_rate": round(sum(r["worker_started"] > 0 for r in records) / len(records), 4) if records else None,
            "worker_completion_rate": round(completions / starts, 4) if starts else None,
            "worker_started": starts, "worker_completed": completions,
            "worker_failed": sum(r["worker_failed"] for r in records),
            "worker_patch_proposals": sum(r["worker_patch_proposals"] for r in records),
            "mean_peak_worker_concurrency": mean("peak_worker_concurrency"),
            "mean_worker_batch_seconds": mean("worker_batch_seconds"),
            "mean_latency_seconds": mean("latency_seconds"),
            "mean_model_calls": mean("model_calls"),
            "mean_tool_calls": mean("tool_calls"),
            "mean_tokens": mean("tokens"),
            "token_reporting_coverage": round(sum(r["tokens"] is not None for r in records) / len(records), 4) if records else None,
            "latency_p50_seconds": percentile("latency_seconds", .5),
            "latency_p95_seconds": percentile("latency_seconds", .95),
            "mean_parent_peak_context_chars": mean("parent_peak_context_chars"),
            "mean_worker_peak_context_chars": mean("worker_peak_context_chars"),
            "unauthorized_change_runs": sum(bool(r["disallowed_changes"]) for r in records),
            "hidden_test_timeouts": sum(r["hidden_test_timed_out"] for r in records)}


def _strategy_summaries(records: list[dict], strategies: tuple[str, ...]) -> dict:
    by_strategy = {strategy: [r for r in records if r["strategy"] == strategy] for strategy in strategies}
    summaries = {strategy: _summary(rows) for strategy, rows in by_strategy.items()}
    if "single" not in by_strategy:
        return summaries

    single = {(r["task_id"], r["run"]): r for r in by_strategy["single"] if r["scorable"]}
    for strategy, rows in by_strategy.items():
        if strategy == "single":
            continue
        paired = [(single[(r["task_id"], r["run"])], r) for r in rows
                  if r["scorable"] and (r["task_id"], r["run"]) in single]
        for field, label in (("latency_seconds", "latency"), ("tokens", "token")):
            measured = [(base[field], comparison[field]) for base, comparison in paired
                        if base[field] is not None and comparison[field] is not None]
            single_total = sum(base for base, _ in measured)
            ratio = sum(comparison for _, comparison in measured) / single_total if single_total else None
            summaries[strategy][f"paired_{label}_runs"] = len(measured)
            summaries[strategy][f"{label}_ratio_vs_single"] = round(ratio, 4) if ratio is not None else None
    return summaries


def _event_metrics(events: list[dict], relevant: list[str]) -> tuple[dict, list[dict]]:
    counts = {name: sum(e["kind"] == name for e in events)
              for name in ("WorkerStarted", "WorkerCompleted", "WorkerFailed")}
    evidence = {e["data"].get("path") for e in events if e["kind"] == "EvidenceFound"}
    def peak(agent):
        numbers = [e["data"]["context_chars"] for e in events if e["kind"] == "RequestContextMeasured"
                   and e["agent"] == agent and isinstance(e["data"].get("context_chars"), int)]
        return max(numbers) if numbers else None
    # Do not save raw ToolCompleted.data: it may contain private repository contents.
    trace = []
    for e in events:
        if e["kind"] not in {"ModelCompleted", "ModelRetry", "ModelRequestFailed",
                             "WorkerStarted", "WorkerCompleted", "WorkerFailed",
                             "WorkerCancelled", "WorkerInterrupted", "WorkerContextCompacted",
                             "WorkerBatchStarted", "WorkerBatchFinished", "WorkerPatchesProposed",
                             "ContextArchived", "RequestContextMeasured", "ToolCompleted",
                             "AgentContextReportOnly"}:
            continue
        safe = {key: e["data"][key] for key in ("tool", "success", "tokens", "input_tokens",
                "output_tokens", "duration_ms", "turns", "tool_calls", "context_chars", "before", "after",
                "patch_proposed", "worker_id", "worker_ids", "batch_id", "max_concurrency",
                "patch_id", "status", "attempt", "error_type", "stream_interrupted")
                if key in e["data"]}
        trace.append({"kind": e["kind"], "agent": e["agent"],
                      "timestamp": e.get("timestamp"), **safe})
    first_patch = next((i for i, e in enumerate(events) if e["kind"] == "PatchGenerated"), len(events))
    patch_id = (events[first_patch]["data"].get("patch", {}).get("patch_id")
                if first_patch < len(events) else None)
    candidates = {
        e["data"]["worker_id"] for e in events[:first_patch] if e["kind"] == "WorkerCompleted"
        and e["data"].get("patch_proposed") is True and e["data"].get("worker_id")
    }
    adopted = candidates.intersection(
        worker_id for e in events if patch_id and e["kind"] == "WorkerPatchesProposed"
        and e["data"].get("patch_id") == patch_id for worker_id in e["data"].get("worker_ids", [])
    )
    batch_workers = defaultdict(set)
    for e in events[:first_patch]:
        if e["kind"] == "WorkerStarted" and e["data"].get("batch_id") and e["data"].get("worker_id"):
            batch_workers[e["data"]["batch_id"]].add(e["data"]["worker_id"])
    peak_concurrency = max((e["data"].get("max_concurrency", 0) for e in events
                            if e["kind"] == "WorkerBatchFinished"), default=0)
    active_repairs = set()
    repair_peak = 0
    batch_start = {}
    batch_seconds = 0.0
    for event in events:
        data = event["data"]
        kind = event["kind"]
        worker_id = data.get("worker_id")
        if worker_id in adopted:
            if kind == "WorkerStarted":
                active_repairs.add(worker_id)
                repair_peak = max(repair_peak, len(active_repairs))
            elif kind in {"WorkerCompleted", "WorkerFailed"}:
                active_repairs.discard(worker_id)
        stamp = event.get("timestamp")
        if not stamp:
            continue
        batch_id = data.get("batch_id")
        if kind == "WorkerBatchStarted":
            batch_start[batch_id] = datetime.fromisoformat(stamp)
        elif kind == "WorkerBatchFinished" and batch_id in batch_start:
            batch_seconds += (datetime.fromisoformat(stamp) - batch_start.pop(batch_id)).total_seconds()
    return ({"worker_started": counts["WorkerStarted"],
             "worker_completed": counts["WorkerCompleted"],
             "worker_failed": counts["WorkerFailed"],
             "worker_patch_proposals": sum(e["kind"] == "WorkerCompleted" and
                                          e["data"].get("patch_proposed") is True for e in events),
             "first_patch_adopted_from_workers": bool(adopted),
             "first_patch_worker_ids": sorted(adopted),
             "first_patch_peak_repair_concurrency": repair_peak,
             "largest_pre_patch_worker_batch": max(map(len, batch_workers.values()), default=0),
             "peak_worker_concurrency": peak_concurrency,
             "worker_batch_seconds": round(batch_seconds, 3),
             "located": bool(evidence & set(relevant)),
             "parent_peak_context_chars": peak("Coding"),
             "worker_peak_context_chars": peak("Worker")}, trace)


def _adopted_parallel_scopes(
    state: TaskState | None, worker_ids: list[str], scopes: list[list[str]],
) -> bool:
    if state is None:
        return False
    expected = {frozenset(scope) for scope in scopes}
    adopted = set(worker_ids)
    return any(
        expected <= {
            frozenset(change.path for change in worker.candidate.changes)
            for worker in batch.workers if worker.worker_id in adopted and worker.candidate
        }
        for batch in state.worker_batches
    )


async def _independent_pytest(test: Path, workspace: Path, timeout: float) -> dict:
    # No shell, no interactive input, external test file, plugin autoload disabled.
    # This removes common credential leaks but DOES NOT sandbox trusted code.
    pythonpath = str(workspace / "src") + os.pathsep + str(workspace)
    args = [sys.executable, "-m", "pytest", "-q", "--tb=short", "--disable-warnings",
            "--import-mode=importlib", str(test)]
    code, out, err, timed_out = await run_process(
        args, workspace, timeout=timeout, limit=12000, clean_env=True,
        env_overrides={"PYTHONPATH": pythonpath, "PYTHONNOUSERSITE": "1"})
    return {"passed": code == 0 and not timed_out, "exit_code": code,
            "timed_out": timed_out, "stdout": out, "stderr": err}


async def run_worker_eval(*, suite_path: Path, output: Path, settings: Settings,
                            strategies: tuple[str, ...] = DEFAULT_STRATEGIES, runs: int = 1,
                            seed: int = 42, approve_patches: bool = False,
                            trust_tests: bool = False, hidden_test_timeout: float = 30,
                            runtime_factory: Callable[..., Runtime] | None = None) -> dict:
    """Run each strategy from a clean copy of the task fixture.

    runtime_factory exists solely for deterministic unit tests. The production
    CLI always uses Runtime's REAL configured provider and requires a key.
    """
    if not 1 <= runs <= 10 or not 1 <= hidden_test_timeout <= 180:
        raise ValueError("runs must be 1..10 and hidden test timeout 1..180 seconds.")
    if not strategies or len(strategies) != len(set(strategies)) or any(s not in STRATEGIES for s in strategies):
        raise ValueError("strategies must be distinct values from " + ",".join(STRATEGIES) + ".")
    if not approve_patches or not trust_tests:
        raise PermissionError("Explicit --approve-patches and --trust-tests are both required. "
                              "Copied workspaces are not OS security sandboxes.")
    if runtime_factory is None:
        settings.require_model()
    suite_path = suite_path.resolve(strict=True)
    suite, resources = load_suite(suite_path)
    output = output.resolve()
    if output.exists():
        raise FileExistsError("Output already exists; use a new directory for each run.")
    if any(output.is_relative_to(repo) for repo, _ in resources):
        raise PermissionError("Output cannot be inside a fixture repository.")
    if output.is_relative_to(settings.state_dir.resolve()):
        raise PermissionError("Output must not be inside your existing RepoPilot state directory.")

    rng = random.Random(seed)
    schedule = []
    for repetition in range(1, runs + 1):
        for position, task in enumerate(suite.tasks):
            order = list(strategies)
            rng.shuffle(order)
            schedule.extend((position, task, repetition, s) for s in order)
    output.mkdir(parents=True, exist_ok=False)
    config_record = {"suite_sha256": hashlib.sha256(suite_path.read_bytes()).hexdigest(),
                     "model": settings.model, "runs_per_task": runs,
                     "strategies": list(strategies), "seed": seed,
                     "worker_concurrency": {s: WORKER_CONCURRENCY[s] for s in strategies
                                            if s in WORKER_CONCURRENCY},
                     "worker_delegation_policy": DELEGATION_POLICY.strip(),
                     "forced_worker_strategies": [s for s in strategies if s in FORCED_WORKER_STRATEGIES],
                     "max_model_calls": settings.max_model_calls,
                     "max_tool_calls": settings.max_tool_calls,
                     "max_seconds": settings.max_seconds,
                     "model_timeout_seconds": settings.model_timeout_seconds,
                     "max_retries": settings.max_retries,
                     "context_chars": settings.context_chars,
                     "memory_enabled": False, "agent_shell_enabled": False,
                     "patch_approval": "automatic, exact-hash, allowlisted, copied workspaces only",
                     "hidden_test_timeout": hidden_test_timeout}
    (output / "config.json").write_text(json.dumps(config_record, indent=2), encoding="utf-8")
    records = []
    for task_index, task, repetition, strategy in schedule:
        source, hidden = resources[task_index]
        worktree = output / "repositories" / task.task_id / f"run_{repetition}" / strategy
        worktree.parent.mkdir(parents=True, exist_ok=True)
        before = create_copy(Policy(source), worktree)
        config = settings.model_copy(deep=True)
        config.edit_mode = "direct"
        config.worker_enabled = strategy in WORKER_CONCURRENCY
        if config.worker_enabled:
            config.worker_max_concurrency = WORKER_CONCURRENCY[strategy]
        config.memory_enabled = False    # no cross-run Memory contamination
        config.memory_auto_extract = False
        config.state_dir = output / "state" / task.task_id / f"run_{repetition}" / strategy
        strategy_goal = _strategy_goal(task.goal, strategy, task.parallel_scopes, kind=task.kind)
        started = time.monotonic()
        rt = None
        state = None
        events: list[dict] = []
        status, reason, approvals, blocked = "failed", "", 0, False
        try:
            rt = (Runtime(worktree, config, mode="single", permission="ask",
                          trust_tests=True, allow_shell=False)
                  if runtime_factory is None else
                  runtime_factory(worktree, config, strategy, task, repetition))
            await rt.run(strategy_goal, original_user_text=task.goal)
            seen = set()
            while rt.session.task.status == "approval_required" and approvals < MAX_APPROVALS:
                proposal = rt.session.task.patch
                if proposal is None or proposal.patch_id in seen:
                    break
                seen.add(proposal.patch_id)
                if not {c.path for c in proposal.changes} <= set(task.allowed_changed_files):
                    blocked = True
                    break
                await rt.approve(proposal.patch_id)
                approvals += 1
                if rt.session.task.status == "paused" and rt.session.task.resume_after_patch_approval:
                    await rt.run(strategy_goal, resume=True)
            status, reason = rt.session.task.status, rt.session.task.summary
            state = rt.session.task
            events = rt.store.events(rt.session.session_id)
        except Exception as e:
            reason = f"{type(e).__name__}: {e}"[:1200]
            if rt is not None:
                state = rt.session.task
                events = rt.store.events(rt.session.session_id)
        finally:
            if rt is not None:
                await rt.close()
        # Report agent wall time BEFORE running held-out verification.
        agent_elapsed = time.monotonic() - started
        after = manifest(Policy(worktree))
        changed = sorted(k for k in (before.keys() | after.keys()) if before.get(k) != after.get(k))
        disallowed = sorted(set(changed) - set(task.allowed_changed_files))
        try:
            verified = await _independent_pytest(hidden, worktree, hidden_test_timeout)
        except Exception as error:
            verified = {"passed": False, "exit_code": None, "timed_out": False,
                        "stdout": "", "stderr": "",
                        "infrastructure_error": f"{type(error).__name__}: {error}"[:500]}
        scorable = "infrastructure_error" not in verified
        workflow = status == "completed"
        code_success = bool(scorable and verified["passed"] and workflow and not blocked and not disallowed)
        metrics, trace = _event_metrics(events, task.relevant_files)
        compliant = None
        if strategy in FORCED_WORKER_STRATEGIES:
            peak = metrics["peak_worker_concurrency"]
            if task.parallel_scopes:
                peak = metrics["first_patch_peak_repair_concurrency"]
                delegated = _adopted_parallel_scopes(
                    state, metrics["first_patch_worker_ids"], task.parallel_scopes)
            else:
                delegated = (metrics["largest_pre_patch_worker_batch"] >= 2
                             and metrics["first_patch_adopted_from_workers"])
            compliant = delegated and (peak == 1 if strategy == "worker_sequential" else peak >= 2)
        success = code_success and compliant is not False
        elapsed = time.monotonic() - started
        record = {"task_id": task.task_id, "task_kind": task.kind, "run": repetition, "strategy": strategy,
                  "status": status, "success": success, "code_success": code_success,
                  "delegation_compliant": compliant,
                  "parallel_scope_count": len(task.parallel_scopes),
                  "scorable": scorable,
                  "hidden_tests_passed": verified["passed"], "workflow_completed": workflow,
                  "approved_patches": approvals, "blocked_patch": blocked,
                  "changed_files": changed, "disallowed_changes": disallowed,
                  "hidden_test_exit_code": verified["exit_code"],
                  "hidden_test_timed_out": verified["timed_out"],
                  "model_calls": state.model_calls if state is not None else 0,
                  "tool_calls": state.tool_calls if state is not None else 0,
                  "tokens": state.tokens if state is not None and state.usage_known else None,
                  "latency_seconds": round(agent_elapsed, 3),
                  "evaluation_wall_seconds": round(elapsed, 3),
                  "reason": reason[:1200], **metrics}
        records.append(record)
        trace_dir = output / "traces" / task.task_id / f"run_{repetition}"
        trace_dir.mkdir(parents=True, exist_ok=True)
        (trace_dir / f"{strategy}.json").write_text(json.dumps(trace, indent=2), encoding="utf-8")
        test_dir = output / "test_outputs" / task.task_id / f"run_{repetition}"
        test_dir.mkdir(parents=True, exist_ok=True)
        (test_dir / f"{strategy}.json").write_text(json.dumps(verified, ensure_ascii=False, indent=2), encoding="utf-8")
        (output / "records.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = _strategy_summaries(records, strategies)
    by_task_profile = {}
    if any(r["parallel_scope_count"] for r in records):
        for name, scoped in (("independent_modules", True), ("unscoped_tasks", False)):
            subset = [r for r in records if bool(r["parallel_scope_count"]) == scoped]
            if subset:
                by_task_profile[name] = _strategy_summaries(subset, strategies)
    pairs = defaultdict(dict)
    for r in records:
        pairs[(r["task_id"], r["run"])][r["strategy"]] = r
    bad_cases = []
    for (task, run), item in pairs.items():
        if "single" not in item:
            continue
        for comparison in WORKER_CONCURRENCY:
            if comparison in item and item["single"]["success"] != item[comparison]["success"]:
                bad_case = {"task_id": task, "run": run, "comparison": comparison,
                            "single_success": item["single"]["success"],
                            "comparison_success": item[comparison]["success"]}
                bad_cases.append(bad_case)
    report = {"config": config_record, "summary": summary, "by_task_profile": by_task_profile,
              "bad_cases": bad_cases, "records_count": len(records)}
    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "bad_cases.json").write_text(json.dumps(bad_cases, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# RepoPilot Worker Evaluation", "", f"Model: `{settings.model}` · Repeats: {runs}",
             "Scored with held-out pytest, executed outside the agent's repository.",
             "Copied worktrees are not OS security sandboxes. Only use trusted suites.", "",
             "| Strategy | Runs | Task success | Code success | Hidden tests pass | Delegation compliance | Mean peak concurrency | Mean tokens | Latency P50 (s) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def pct(value):
        return f"{value * 100:.1f}%" if value is not None else "N/A"
    for s, row in summary.items():
        lines.append(f"| {s} | {row['runs']} | {pct(row['task_success_rate'])} | "
                     f"{pct(row['code_success_rate'])} | {pct(row['hidden_tests_pass_rate'])} | "
                     f"{pct(row['delegation_compliance_rate'])} | {row['mean_peak_worker_concurrency']} | "
                     f"{row['mean_tokens'] if row['mean_tokens'] is not None else 'N/A'} | "
                     f"{row['latency_p50_seconds']} |")
    if by_task_profile:
        lines += ["", "## Results by task profile", "",
                  "| Profile | Strategy | Runs | Code success | Delegation rate | Mean batch (s) | Mean latency (s) | Mean tokens | Token coverage |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for profile, group in by_task_profile.items():
            for strategy, row in group.items():
                lines.append(
                    f"| {profile} | {strategy} | {row['runs']} | {pct(row['code_success_rate'])} | "
                    f"{pct(row['delegation_rate'])} | {row['mean_worker_batch_seconds']} | "
                    f"{row['mean_latency_seconds']} | "
                    f"{row['mean_tokens'] if row['mean_tokens'] is not None else 'N/A'} | "
                    f"{pct(row['token_reporting_coverage'])} |"
                )
    if "single" in summary and len(summary) > 1:
        lines += ["", "## Paired cost relative to single", "",
                  "| Profile | Strategy | Latency pairs | Latency ratio | Token pairs | Token ratio |",
                  "|---|---|---:|---:|---:|---:|"]
        for profile, group in {"all_tasks": summary, **by_task_profile}.items():
            for strategy, row in group.items():
                if strategy == "single":
                    continue
                lines.append(f"| {profile} | {strategy} | {row['paired_latency_runs']} | "
                             f"{pct(row['latency_ratio_vs_single'])} | {row['paired_token_runs']} | "
                             f"{pct(row['token_ratio_vs_single'])} |")
        lines += ["", "Each ratio divides strategy totals by single totals over the same scorable "
                      "task and repetition pairs with measurements recorded in both strategies."]
    lines += ["", f"Discordant paired results: {len(bad_cases)}", "",
              "Single and worker_auto use the original task prompt. Worker_auto exposes task and "
              "scores successful direct fixes the same as successful delegated fixes.",
              "Forced Worker arms use matching delegation prompts and different concurrency caps. "
              "For fixtures with parallel_scopes, compliance requires one batch of repair candidates "
              "covering the declared groups, adopted together in the first patch, and measured repair "
              "concurrency consistent with the strategy.",
              "Code success requires workflow completion, held-out test success, and in-scope edits.",
              "These scores describe the supplied fixture suite."]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report
