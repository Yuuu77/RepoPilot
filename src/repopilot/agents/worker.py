from __future__ import annotations

import asyncio
import json
import shutil
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from repopilot.agents.roles import PATCH_TOOLS, WORKER_READ_TOOLS, WORKER_SYSTEM
from repopilot.core.context import ToolOutputArchive, estimated_chars, micro_compact
from repopilot.core.events import EventBus
from repopilot.core.llm import is_retryable_model_error
from repopilot.core.models import FileChange, PatchProposal, PatchSpec, ReadProgress, StrictModel, WorkerRecord
from repopilot.core.tool_registry import Tool, ToolRegistry
from repopilot.memory.retriever import format_memories
from repopilot.tools.edit_tools import MAX_PATCH_FILE_BYTES, digest, proposal, read_patch_source
from repopilot.tools.file_tools import ReadInput, ReadToolOutputInput, patch_tools, read_source

if TYPE_CHECKING:
    from repopilot.core.runtime import Runtime


MAIN_CALL_RESERVE = 2


class WorkerBudgetExceeded(RuntimeError):
    """Stop the batch when its shared allowance has been spent."""


class SubmitWorkerPatchInput(StrictModel):
    rationale: str


@dataclass(frozen=True)
class DraftFile:
    content: str | None
    original_hash: str | None


class Worker:
    def __init__(self, runtime: Runtime, batch_id: str, record: WorkerRecord):
        self.runtime, self.record = runtime, record
        self.read_progress: dict[str, ReadProgress] = {}
        self.draft: dict[str, DraftFile] = {}
        self.candidate: PatchProposal | None = None
        self.stage_failed_this_turn = False
        archive_id = f"{record.worker_id}_{record.attempts}"
        self.archive = ToolOutputArchive(runtime.settings.state_dir, archive_id)

        def forward(event):
            runtime.bus.emit(event.kind, "Worker", batch_id=batch_id,
                             worker_id=record.worker_id, **event.data)

        self.bus = EventBus(runtime.session.session_id, [forward])
        self.registry = ToolRegistry(runtime.policy, self.bus)
        # These handlers only read. Everything that writes execution state is
        # bound here rather than reusing a closure over the main task.
        for name in sorted(WORKER_READ_TOOLS - {"read_file", "read_tool_output"}):
            self.registry.register(runtime.registry.tools[name])
        self.registry.register(Tool(
            "read_file", runtime.registry.tools["read_file"].description, ReadInput, "read", self.read,
        ))
        self.registry.register(Tool(
            "read_tool_output", "Read a bounded range of your archived tool output.",
            ReadToolOutputInput, "read", self.read_archive,
        ))
        self.allowed_tools = set(WORKER_READ_TOOLS)
        if record.write_files and runtime.policy.mode != "read-only":
            self.allowed_tools.update(PATCH_TOOLS | {"submit_worker_patch"})
            for tool in patch_tools(runtime.policy, self.stage, read_text=self.read_text,
                                    is_file=self.is_file):
                self.registry.register(tool)
            self.registry.register(Tool(
                "submit_worker_patch", "Finish the repair and submit all staged edits as one candidate. "
                "A successful submission ends this Worker. Include the repair rationale.",
                SubmitWorkerPatchInput, "proposal", self.submit_patch,
            ))

    def read_text(self, path: str) -> str:
        policy = self.runtime.policy
        name = policy.path(path).relative_to(policy.root).as_posix()
        staged = self.draft.get(name)
        if staged is None:
            return policy.read(name)
        if staged.content is None:
            raise FileNotFoundError(f"File is deleted in this Worker's draft: {name}")
        return staged.content

    def is_file(self, path: str) -> bool:
        policy = self.runtime.policy
        target = policy.path(path)
        staged = self.draft.get(target.relative_to(policy.root).as_posix())
        return target.is_file() if staged is None else staged.content is not None

    async def read(self, args: ReadInput) -> dict:
        return read_source(self.runtime.policy, self.bus, self.read_progress, args,
                           agent="Worker", source=self.read_text(args.path))

    async def read_archive(self, args: ReadToolOutputInput) -> dict:
        return self.archive.read(args.output_id, args.start, args.limit)

    def missing_required_files(self) -> list[str]:
        return sorted(set(self.record.required_files) - self.draft.keys())

    def stage(self, spec: PatchSpec) -> dict:
        policy = self.runtime.policy
        allowed = set(self.record.write_files)
        draft = self.draft.copy()
        seen = set()
        for change in spec.changes:
            target = policy.path(change.path)
            name = target.relative_to(policy.root).as_posix()
            if name not in allowed:
                raise PermissionError(f"File outside this Worker's write_files: {name}")
            if name.casefold() in seen:
                raise ValueError("Duplicate or case-colliding paths in patch.")
            seen.add(name.casefold())

            staged = draft.get(name)
            if staged is None:
                original = read_patch_source(target)
                original_hash = None
                if original is not None:
                    original.decode("utf-8")
                    original_hash = digest(original)
            else:
                original_hash = staged.original_hash
            content = change.content
            new_hash = None
            if content is not None:
                encoded = content.encode("utf-8")
                if len(encoded) > MAX_PATCH_FILE_BYTES:
                    raise ValueError("Patch replacement too large.")
                new_hash = digest(encoded)
            if new_hash == original_hash:
                draft.pop(name, None)
            else:
                draft[name] = DraftFile(content, original_hash)
        self.draft = draft
        return {"staged_files": list(draft), "missing_required_files": self.missing_required_files()}

    async def submit_patch(self, args: SubmitWorkerPatchInput) -> dict:
        if self.stage_failed_this_turn:
            raise ValueError("A draft edit in this reply failed. Review the tool results before submitting.")
        missing = self.missing_required_files()
        if missing:
            raise ValueError("Stage changes for required files before submitting: " + ", ".join(missing))
        if not self.draft:
            raise ValueError("Stage at least one actual change before submitting.")
        changes = [FileChange(path=name, content=entry.content) for name, entry in self.draft.items()]
        before = {name: entry.original_hash for name, entry in self.draft.items()}
        spec = PatchSpec(rationale=args.rationale, changes=changes)
        self.candidate = proposal(self.runtime.policy, spec, expected_before=before)
        return {"candidate_id": self.candidate.patch_id, "files": list(self.candidate.before)}

    async def memory_note(self) -> list[dict]:
        rt = self.runtime
        settings = rt.settings
        if not rt.memory_enabled:
            return []
        try:
            result = await rt.search_memories(self.record.prompt, worker=self.record,
                                              bus=self.bus, reserve=MAIN_CALL_RESERVE + 1)
            self.record.recalled_memory_ids = [record.id for record in result.records]
            self.bus.emit("WorkerMemoryRecalled", count=len(result.records),
                          ids=self.record.recalled_memory_ids, mode=result.mode, degraded=result.degraded)
            note = format_memories(result.records, settings.memory_max_chars)
            return [{"role": "assistant", "content": note}] if note else []
        except Exception as error:
            self.bus.emit("WorkerMemoryRecallFailed", error_type=type(error).__name__)
            return []

    def compact(self, messages: list[dict], system: str, tools: list[dict], *,
                keep_archive_reply: bool = False) -> int:
        settings = self.runtime.settings
        # Let the model see an explicitly requested archive page before it can
        # be compacted again. The hard limit still applies to the request.
        target = (settings.context_chars if keep_archive_reply
                  else min(settings.context_soft_limit, int(settings.context_chars * 0.8)))
        before = estimated_chars(messages, system, tools)
        if before <= target:
            return before
        changed = micro_compact(messages, self.archive, keep_recent=0,
                                target=target, system=system, tools=tools)
        after = estimated_chars(messages, system, tools)
        if after > target:
            for message in messages:
                content = message.get("content")
                if (message.get("role") == "tool" and isinstance(content, str)
                        and content.startswith("[Archived tool output: ") and "\n" in content):
                    message["content"] = content.partition("\n")[0]
                    after = estimated_chars(messages, system, tools)
                    if after <= target:
                        break
        if after < before:
            self.bus.emit("WorkerContextCompacted", before=before, after=after, archived_results=changed)
        return after

    async def complete(self, request: list[dict], tools: list[dict]):
        rt = self.runtime
        task, settings = rt.session.task, rt.settings
        for retry in range(settings.max_retries + 1):
            # No await between the check and charge. All Workers share the
            # main event loop and leave capacity for integration and follow-up.
            if task.model_calls >= settings.max_model_calls - MAIN_CALL_RESERVE:
                raise WorkerBudgetExceeded("Shared model-call budget reached the main-agent reserve.")
            task.model_calls += 1
            self.record.model_calls += 1
            rt.persist()
            started = time.monotonic()
            try:
                reply = await rt.provider.complete(request, tools, lambda _text: None)
            except asyncio.CancelledError:
                task.usage_known = self.record.usage_known = False
                raise
            except Exception as error:
                task.usage_known = self.record.usage_known = False
                error_type = type(error).__name__
                if retry == settings.max_retries or not is_retryable_model_error(error):
                    self.bus.emit("ModelRequestFailed", model=settings.model, error_type=error_type)
                    raise RuntimeError(f"Worker model request failed ({error_type}).") from error
                self.bus.emit("ModelRetry", attempt=retry + 1, error_type=error_type)
                await asyncio.sleep(min(2 ** retry, 8))
                continue
            if reply.tokens is None:
                task.usage_known = self.record.usage_known = False
            else:
                task.tokens += reply.tokens
                self.record.tokens += reply.tokens
            self.bus.emit("ModelCompleted", model=settings.model, tokens=reply.tokens,
                          input_tokens=reply.input_tokens, output_tokens=reply.output_tokens,
                          duration_ms=round((time.monotonic() - started) * 1000, 2),
                          finish_reason=reply.finish_reason, tool_call_ids=[c.id for c in reply.calls])
            return reply

    async def run(self) -> str:
        rt = self.runtime
        task, settings = rt.session.task, rt.settings
        tools = self.registry.definitions(self.allowed_tools)
        system = WORKER_SYSTEM + "\nRepository: " + str(rt.policy.root)
        system += "\nAllowed proposal paths: " + json.dumps(self.record.write_files, ensure_ascii=False)
        if self.record.required_files:
            system += "\nRequired changed paths: " + json.dumps(self.record.required_files, ensure_ascii=False)
        try:
            messages = await self.memory_note()
            original = task.original_user_text or task.memory_original_user_text or task.goal
            if original and original != self.record.prompt:
                messages.append({"role": "user", "content": "[Original user request]\n" + original})
            messages.append({"role": "user", "content": self.record.prompt})
            archive_reply = False
            for _ in range(settings.worker_max_turns):
                size = self.compact(messages, system, tools, keep_archive_reply=archive_reply)
                if size > settings.context_chars:
                    raise RuntimeError("Worker context limit reached. Narrow the subtask.")
                self.bus.emit("RequestContextMeasured", context_chars=size)
                reply = await self.complete([{"role": "system", "content": system}, *messages], tools)
                if reply.finish_reason in {"length", "content_filter"}:
                    raise RuntimeError("Worker model response truncated or blocked.")
                if not reply.calls:
                    if self.draft or self.record.required_files:
                        raise RuntimeError("Worker stopped without submitting its changes with submit_worker_patch.")
                    if not reply.text.strip():
                        raise RuntimeError("Worker returned an empty report.")
                    return reply.text.strip()
                if any(not c.id for c in reply.calls) or len({c.id for c in reply.calls}) != len(reply.calls):
                    raise ValueError("Malformed or duplicate Worker tool call IDs.")
                messages.append({"role": "assistant", "content": reply.text or None, "tool_calls": [
                    {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                    for c in reply.calls
                ]})
                archive_reply = False
                self.stage_failed_this_turn = False
                for call in reply.calls:
                    if task.tool_calls >= settings.max_tool_calls - MAIN_CALL_RESERVE:
                        raise WorkerBudgetExceeded("Shared tool-call budget reached the main-agent reserve.")
                    task.tool_calls += 1
                    self.record.tool_calls += 1
                    rt.persist()
                    result = await self.registry.execute(call.name, call.arguments, "Worker", self.allowed_tools)
                    if call.name in PATCH_TOOLS and not result.success:
                        self.stage_failed_this_turn = True
                    if call.name == "submit_worker_patch" and result.success and self.candidate is not None:
                        return self.candidate.rationale.strip() or "Candidate patch prepared for review."
                    serialized = result.model_dump_json()
                    if call.name == "read_tool_output" and result.success:
                        archive_reply = True
                    elif len(serialized) > settings.tool_result_preview_chars:
                        serialized = self.archive.archive_message(
                            serialized, preview_chars=min(1200, settings.tool_result_preview_chars),
                        )
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": serialized})
            raise RuntimeError("Worker turn limit reached without a report or candidate patch.")
        finally:
            shutil.rmtree(self.archive.directory, ignore_errors=True)
