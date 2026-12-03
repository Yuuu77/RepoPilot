from __future__ import annotations

import asyncio
import json
import time
from typing import TYPE_CHECKING

from pydantic import Field

from repopilot.agents.worker import Worker, WorkerBudgetExceeded
from repopilot.core.models import PatchSpec, StrictModel, WorkerBatch, WorkerRecord, WorkerSpec
from repopilot.core.permissions import Policy
from repopilot.core.tool_registry import Tool
from repopilot.tools.edit_tools import verify_patch

if TYPE_CHECKING:
    from repopilot.core.runtime import Runtime


MAX_BATCH_SIZE = 8
RETRYABLE = {"failed", "timed_out", "interrupted", "cancelled"}


class BatchInput(StrictModel):
    tasks: list[WorkerSpec] = Field(min_length=1, max_length=MAX_BATCH_SIZE)


class WorkerIds(StrictModel):
    worker_ids: list[str] = Field(min_length=1, max_length=MAX_BATCH_SIZE)


class ReadWorkerInput(StrictModel):
    worker_id: str | None = None
    start: int = Field(default=0, ge=0)
    limit: int = Field(default=4000, ge=1, le=8000)


class ResolveWorkerInput(StrictModel):
    worker_id: str
    evidence: str = Field(min_length=1, max_length=1200)


def interrupt_workers(batches: list[WorkerBatch]) -> None:
    for batch in batches:
        for worker in batch.workers:
            if worker.status in {"queued", "running"}:
                worker.status = "interrupted"
                worker.error = "Execution stopped before a result was saved. Retry starts a fresh context."


def worker_brief(worker: WorkerRecord) -> dict:
    return {"worker_id": worker.worker_id, "label": worker.label, "status": worker.status,
            "required": worker.required, "resolution": worker.resolution,
            "report": worker.report[:500], "error": worker.error[:500],
            "candidate_id": worker.candidate.patch_id if worker.candidate else None,
            "files": list(worker.candidate.before) if worker.candidate else [],
            "model_calls": worker.model_calls, "tool_calls": worker.tool_calls,
            "tokens": worker.tokens if worker.usage_known else None,
            "elapsed_seconds": round(worker.elapsed, 3)}


def worker_file_paths(policy: Policy, values: list[str], field: str) -> list[str]:
    paths = []
    seen = set()
    for raw in values:
        path = policy.path(raw)
        if path == policy.root or path.is_dir():
            raise ValueError(f"{field} must name individual files: {raw}")
        name = path.relative_to(policy.root).as_posix()
        if name.casefold() in seen:
            raise ValueError(f"Duplicate {field} path: {name}")
        seen.add(name.casefold())
        paths.append(name)
    return paths


class WorkerPool:
    def __init__(self, runtime: Runtime):
        self.runtime = runtime

    def register_tools(self) -> None:
        rt = self.runtime
        for tool in (
            Tool("task", "Run 1 to 8 independent subtasks in a bounded parallel Worker pool. "
                 "Give each task its own goal and constraints. Set write_files to the exact files it may propose "
                 "changes to and use required_files for paths that must be changed. Omit both for analysis. "
                 "Returns results and candidate IDs without applying edits.",
                 BatchInput, "read", self.delegate, timeout=rt.settings.max_seconds + 5),
            Tool("retry_workers", "Restart interrupted or failed Workers from one batch using their existing IDs. "
                 "Completed Workers keep their stored results.",
                 WorkerIds, "read", self.retry, timeout=rt.settings.max_seconds + 5),
            Tool("read_worker_result", "Read a range of a saved Worker report, file evidence, and candidate diff. "
                 "Omit worker_id to list saved Workers. Use start and limit for character pagination.",
                 ReadWorkerInput, "read", self.read_result),
            Tool("resolve_worker_failure", "Record how you handled an unsuccessful Worker. Cite verified evidence "
                 "or explain how its work was superseded. Retry the Worker if its work is still needed.",
                 ResolveWorkerInput, "read", self.resolve_failure),
            Tool("propose_worker_patches", "Combine selected completed Worker candidates into one human-reviewed "
                 "Patch. Uses saved file contents and rejects stale sources and overlapping paths.",
                 WorkerIds, "proposal", self.propose_patches),
        ):
            rt.registry.register(tool)

    def find(self, worker_id: str) -> tuple[WorkerBatch, WorkerRecord]:
        for batch in self.runtime.session.task.worker_batches:
            for worker in batch.workers:
                if worker.worker_id == worker_id:
                    return batch, worker
        raise ValueError(f"Worker does not belong to this task: {worker_id}")

    def select(self, ids: list[str]) -> list[tuple[WorkerBatch, WorkerRecord]]:
        if len(set(ids)) != len(ids):
            raise ValueError("Provide each Worker ID only once.")
        return [self.find(worker_id) for worker_id in ids]

    async def delegate(self, args: BatchInput) -> dict:
        rt = self.runtime
        workers = []
        for spec in args.tasks:
            label, prompt = spec.label.strip(), spec.prompt.strip()
            if not label or not prompt:
                raise ValueError("Worker label and prompt must contain text.")
            if spec.write_files:
                rt.policy.check("proposal", "model")
            paths = worker_file_paths(rt.policy, spec.write_files, "write_files")
            required_paths = worker_file_paths(rt.policy, spec.required_files, "required_files")
            if not set(required_paths) <= set(paths):
                raise ValueError("required_files must be a subset of write_files.")
            workers.append(WorkerRecord(label=label, prompt=prompt, write_files=paths,
                                        required_files=required_paths, required=spec.required))
        batch = WorkerBatch(workers=workers)
        rt.session.task.worker_batches.append(batch)
        return await self.run_batch(batch, workers)

    async def retry(self, args: WorkerIds) -> dict:
        selected = self.select(args.worker_ids)
        batch = selected[0][0]
        if any(owner is not batch for owner, _ in selected):
            raise ValueError("Retry Workers from one batch at a time.")
        workers = [worker for _, worker in selected]
        for worker in workers:
            if worker.status not in RETRYABLE or worker.resolution:
                raise ValueError(f"Worker {worker.worker_id} is not eligible for retry.")
            if worker.write_files:
                self.runtime.policy.check("proposal", "model")
        for worker in workers:
            worker.status = "queued"
            worker.error = ""
            worker.recalled_memory_ids = []
        return await self.run_batch(batch, workers)

    async def run_batch(self, batch: WorkerBatch, workers: list[WorkerRecord]) -> dict:
        rt = self.runtime
        limit = min(len(workers), rt.settings.worker_max_concurrency)
        slots = asyncio.Semaphore(limit)
        active = peak = 0

        async def execute(worker: WorkerRecord):
            nonlocal active, peak
            async with slots:
                active += 1
                peak = max(peak, active)
                try:
                    await self.run_worker(batch.batch_id, worker)
                finally:
                    active -= 1

        rt.persist()
        rt.bus.emit("WorkerBatchStarted", "Worker", batch_id=batch.batch_id,
                    count=len(workers), concurrency_limit=limit)
        try:
            async with asyncio.TaskGroup() as group:
                for worker in workers:
                    group.create_task(execute(worker), name=worker.worker_id)
        except* WorkerBudgetExceeded:
            pass  # Each attempt already recorded its terminal status and reason.
        finally:
            for worker in workers:
                if worker.status in {"queued", "running"}:
                    worker.status = "cancelled"
                    worker.error = "Batch stopped before the Worker completed."
            rt.persist()
            rt.bus.emit("WorkerBatchFinished", "Worker", batch_id=batch.batch_id,
                        max_concurrency=peak, statuses={w.worker_id: w.status for w in workers})
        return {"batch_id": batch.batch_id, "max_concurrency": peak,
                "workers": [worker_brief(worker) for worker in batch.workers]}

    async def run_worker(self, batch_id: str, record: WorkerRecord) -> None:
        rt = self.runtime
        metadata = {"batch_id": batch_id, "worker_id": record.worker_id, "label": record.label}
        started = time.monotonic()
        record.status = "running"
        record.attempts += 1
        rt.persist()
        rt.bus.emit("WorkerStarted", "Worker", **metadata, attempt=record.attempts)
        error_type = ""
        try:
            worker = Worker(rt, batch_id, record)
            async with asyncio.timeout(rt.settings.worker_timeout_seconds):
                report = await worker.run()
            record.report = report[:rt.settings.worker_max_result_chars]
            record.candidate = worker.candidate
            record.evidence = worker.read_progress
            record.status = "completed"
        except asyncio.CancelledError:
            record.status, record.error = "cancelled", "Worker cancelled before completing."
            error_type = "CancelledError"
            raise
        except WorkerBudgetExceeded as error:
            record.status, record.error = "failed", str(error)
            error_type = type(error).__name__
            raise
        except TimeoutError:
            record.status, record.error = "timed_out", "Worker timed out before completing."
            error_type = "TimeoutError"
        except Exception as error:
            error_type = type(error).__name__
            record.status, record.error = "failed", f"{error_type}: {error}"[:2000]
        finally:
            elapsed = time.monotonic() - started
            record.elapsed += elapsed
            rt.persist()
            if record.status == "completed":
                rt.bus.emit("WorkerCompleted", "Worker", **metadata, turns=record.model_calls,
                            tool_calls=record.tool_calls, tokens=record.tokens if record.usage_known else None,
                            duration_ms=round(elapsed * 1000, 2), result_chars=len(record.report),
                            patch_proposed=record.candidate is not None)
            else:
                rt.bus.emit("WorkerFailed", "Worker", **metadata, error_type=error_type,
                            status=record.status, error=record.error, duration_ms=round(elapsed * 1000, 2))

    async def read_result(self, args: ReadWorkerInput) -> dict:
        if args.worker_id is None:
            value = [dict(worker_brief(worker), batch_id=batch.batch_id)
                     for batch in self.runtime.session.task.worker_batches for worker in batch.workers]
        else:
            batch, worker = self.find(args.worker_id)
            value = dict(worker_brief(worker), batch_id=batch.batch_id, report=worker.report,
                         error=worker.error, evidence={path: progress.model_dump()
                                                       for path, progress in worker.evidence.items()},
                         diff=worker.candidate.diff if worker.candidate else None)
        serialized = json.dumps(value, ensure_ascii=False, indent=2)
        end = min(len(serialized), args.start + args.limit)
        return {"worker_id": args.worker_id, "start": args.start,
                "end": end, "total_chars": len(serialized), "content": serialized[args.start:end]}

    async def resolve_failure(self, args: ResolveWorkerInput) -> dict:
        batch, worker = self.find(args.worker_id)
        if worker.status not in RETRYABLE or worker.resolution:
            raise ValueError("Only an unresolved unsuccessful Worker can be resolved.")
        if not args.evidence.strip():
            raise ValueError("Describe how the Worker requirement was addressed.")
        worker.resolution = args.evidence.strip()
        self.runtime.persist()
        self.runtime.bus.emit("WorkerFailureResolved", "Coding", batch_id=batch.batch_id,
                              worker_id=worker.worker_id, evidence=worker.resolution)
        return worker_brief(worker)

    async def propose_patches(self, args: WorkerIds) -> dict:
        rt = self.runtime
        changes, seen, before, labels = [], set(), {}, []
        for _, worker in self.select(args.worker_ids):
            candidate = worker.candidate
            if worker.status != "completed" or candidate is None:
                raise ValueError(f"Worker has no completed candidate: {worker.worker_id}")
            verify_patch(candidate, candidate.patch_id)
            for change in candidate.changes:
                path = rt.policy.path(change.path).relative_to(rt.policy.root).as_posix()
                if path not in worker.write_files or path not in candidate.before:
                    raise PermissionError(f"Candidate outside Worker's write scope: {path}")
                key = path.casefold()
                if any(key == existing or key.startswith(existing + "/") or existing.startswith(key + "/")
                       for existing in seen):
                    raise ValueError(f"Worker candidate conflict: overlapping path {path}")
                before[path] = candidate.before[path]
                seen.add(key)
                changes.append(change)
            labels.append(worker.label)
        spec = PatchSpec(rationale="Combined Worker candidates: " + ", ".join(labels), changes=changes)
        patch = rt.propose(spec, expected_before=before, continue_after_approval=True)
        rt.bus.emit("WorkerPatchesProposed", "Coding", worker_ids=args.worker_ids, patch_id=patch.patch_id)
        return {"patch_id": patch.patch_id, "files": list(patch.before), "worker_ids": args.worker_ids}
