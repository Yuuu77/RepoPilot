from __future__ import annotations

import json
import re
import time
from pathlib import Path

from pydantic import Field

from repopilot.config import Settings
from repopilot.core.models import StrictModel
from repopilot.core.permissions import Policy
from repopilot.core.runtime import Runtime
from repopilot.tools.edit_tools import create_copy


class BenchmarkTask(StrictModel):
    task_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,50}$")
    repository: str
    goal: str
    relevant_files: list[str]
    kind: str = "fix"


class RetrievalQuery(StrictModel):
    query: str
    relevant_files: list[str] = Field(min_length=1)


async def run_suite(suite: Path, output: Path, settings: Settings, modes: list[str],
                    approve_patches: bool, trust_tests: bool, feedback: str) -> dict:
    from repopilot.evaluation.metrics import summarize
    if modes != ["single"]:
        raise ValueError("Only single-agent evaluation is supported; modes must be ['single'].")
    settings.require_model()
    if approve_patches and not trust_tests:
        raise PermissionError("Automated patch benchmarking requires --trust-tests.")
    data = json.loads(suite.read_text(encoding="utf-8"))
    tasks = [BenchmarkTask.model_validate(item) for item in data["tasks"]]
    if len(tasks) > 100 or len({t.task_id for t in tasks}) != len(tasks):
        raise ValueError("Suite must contain at most 100 unique tasks.")
    if feedback not in {"none", "once", "retry"}:
        raise ValueError("feedback must be none|once|retry")
    output.mkdir(parents=True, exist_ok=False)
    source_policy = Policy(suite.parent)
    records, summaries = [], {}
    for mode in modes:
        for task in tasks:
            source = source_policy.path(task.repository)
            directory = output / "repositories" / mode / task.task_id
            create_copy(Policy(source), directory)
            config = settings.model_copy(deep=True)
            config.edit_mode = "verified"  # Benchmark requires isolated test-copy verification.
            config.state_dir = output / "state"
            if feedback in {"none", "once"}:
                config.max_retries = 0 if feedback == "none" else 1
            runtime = Runtime(directory, config, mode=mode, trust_tests=trust_tests)
            started = time.monotonic()
            try:
                result = await runtime.run(task.goal)
                if approve_patches:
                    seen = set()
                    while runtime.session.task.status == "approval_required":
                        patch = runtime.session.task.patch
                        if patch.patch_id in seen:
                            break
                        seen.add(patch.patch_id)
                        # Explicit CLI benchmark authorization, exact current hash.
                        await runtime.approve(patch.patch_id)
                        if feedback == "none":
                            break
                    result = runtime.result()
                state = runtime.session.task
                paths = set()
                for event in runtime.store.events(runtime.session.session_id):
                    if event["kind"] == "EvidenceFound":
                        paths.add(event["data"]["path"])
                record = {"task": task.task_id, "mode": mode, "feedback": feedback,
                          "located": bool(paths & set(task.relevant_files)),
                          "repaired": bool(state.test and state.test.success) if task.kind == "fix" else None,
                          "status": result.status, "reason": result.text,
                          "tool_calls": state.tool_calls, "model_calls": state.model_calls,
                          "tokens": state.tokens if state.usage_known else None,
                          "latency": time.monotonic() - started,
                          "session_id": runtime.session.session_id,
                          "patch_id": result.patch_id}
            except Exception as error:
                state = runtime.session.task
                record = {"task": task.task_id, "mode": mode, "feedback": feedback,
                          "located": False, "repaired": False if task.kind == "fix" else None,
                          "status": "failed", "reason": f"{type(error).__name__}: {error}"[:2000],
                          "tool_calls": state.tool_calls, "model_calls": state.model_calls,
                          "tokens": state.tokens if state.usage_known else None,
                          "latency": time.monotonic() - started, "session_id": runtime.session.session_id,
                          "patch_id": state.patch.patch_id if state.patch else None}
            finally:
                await runtime.close()
            records.append(record)
            (output / "records.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        summaries[mode] = summarize([r for r in records if r["mode"] == mode])
    report = {"model": settings.model, "feedback": feedback, "records": records, "summary": summaries}
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


async def evaluate_retrieval(runtime: Runtime, queries: list[RetrievalQuery]) -> list[dict]:
    from repopilot.evaluation.metrics import retrieval_metrics
    records = []
    for query in queries:
        for strategy in ("search", "dense", "hybrid"):
            if strategy == "search":
                result = await runtime.registry.execute("search_code", json.dumps({"query": query.query}), "Evaluation")
                paths = [m["path"] for m in (result.data or {}).get("matches", [])]
                mode, degraded = "search", "" if result.success else result.error
            else:
                result = await runtime.index.search(query.query, 50, strategy)
                paths = [r["path"] for r in result["results"]]
                mode, degraded = result["mode"], result["degraded"]
            # Unavailable/degraded strategies are marked, not reported as dense/hybrid results.
            available = not degraded and mode == strategy
            metrics = retrieval_metrics(paths, set(query.relevant_files)) if available else None
            records.append({"query": query.query, "strategy": strategy, "effective_mode": mode,
                            "degraded": degraded, "metrics": metrics, "retrieved_files": paths})
    return records
