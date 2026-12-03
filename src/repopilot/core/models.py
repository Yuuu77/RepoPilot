from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timezone
from os.path import normcase
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToolCall(StrictModel):
    id: str
    name: str
    arguments: str


class ModelReply(StrictModel):
    text: str = ""
    calls: list[ToolCall] = Field(default_factory=list)
    tokens: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    finish_reason: str = "stop"


class ToolResult(StrictModel):
    success: bool
    data: Any = None
    error: str | None = None
    duration: float = 0


class ShellRequest(StrictModel):
    request_id: str
    arguments: dict[str, Any]
    cwd: str
    repo: str
    shell: str
    session_id: str
    policy_version: str
    reasons: list[str]
    nonce: str = Field(default_factory=lambda: uuid4().hex)
    state: Literal["pending", "running", "completed", "rejected", "cancelled", "failed"] = "pending"
    result: ToolResult | None = None
    created_at: str = Field(default_factory=now)


class FileChange(StrictModel):
    path: str
    content: str | None  # None deletes a regular file.


class PatchSpec(StrictModel):
    rationale: str
    changes: list[FileChange] = Field(min_length=1, max_length=20)


class PatchProposal(StrictModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    patch_id: str
    rationale: str
    changes: tuple[FileChange, ...]
    before: dict[str, str | None]  # SHA256 of original bytes, None for new files.
    diff: str
    created_at: str = Field(default_factory=now)


class TestResult(StrictModel):
    success: bool
    exit_code: int | None
    stdout: str
    stderr: str
    duration: float
    timed_out: bool = False
    workspace: str


class TodoItem(StrictModel):
    """Persistent task record. IDs are issued by RepoPilot, never by the model.

    The default ID makes old SQLite sessions (which lacked IDs) load cleanly;
    the next session save persists the migrated ID.
    """
    id: str = Field(default_factory=lambda: "todo_" + uuid4().hex)
    content: str = Field(min_length=1, max_length=300)
    status: Literal["pending", "in_progress", "completed"] = "pending"
    owner: str | None = None
    blocked_by: list[str] = Field(default_factory=list)


class ReadProgress(StrictModel):
    content_sha256: str = ""
    total_lines: int = 0
    ranges: list[list[int]] = Field(default_factory=list)


class WorkerSpec(StrictModel):
    label: str = Field(min_length=1, max_length=100)
    prompt: str = Field(min_length=1, max_length=12000)
    write_files: list[str] = Field(default_factory=list, max_length=20)
    required_files: list[str] = Field(
        default_factory=list, max_length=20,
        description="Optional subset of write_files that must have actual changes in the submitted patch.",
    )
    required: bool = True


class WorkerRecord(WorkerSpec):
    worker_id: str = Field(default_factory=lambda: "worker_" + uuid4().hex)
    status: Literal["queued", "running", "completed", "failed", "timed_out",
                    "interrupted", "cancelled"] = "queued"
    resolution: str = ""
    report: str = ""
    candidate: PatchProposal | None = None
    evidence: dict[str, ReadProgress] = Field(default_factory=dict)
    error: str = ""
    attempts: int = 0
    model_calls: int = 0
    tool_calls: int = 0
    tokens: int = 0
    usage_known: bool = True
    elapsed: float = 0
    recalled_memory_ids: list[str] = Field(default_factory=list)


class WorkerBatch(StrictModel):
    batch_id: str = Field(default_factory=lambda: "batch_" + uuid4().hex)
    workers: list[WorkerRecord]


class TaskState(StrictModel):
    task_id: str = Field(default_factory=lambda: uuid4().hex)
    goal: str = ""
    # The caller can provide the user request separately from expanded files
    # or main-agent orchestration instructions in goal.
    original_user_text: str = ""
    status: str = "idle"
    stage: str = "coding"
    patch: PatchProposal | None = None
    test: TestResult | None = None
    feedback: str = ""
    attempts: int = 0
    model_calls: int = 0
    # Summary model calls are included in model_calls/tokens; these counters split cost.
    summary_calls: int = 0
    summary_completed: int = 0
    summary_tokens: int = 0
    summary_input_tokens: int = 0
    summary_output_tokens: int = 0
    summary_usage_known: bool = True
    summary_split_known: bool = True
    summary_elapsed: float = 0.0
    # Optional S09 extraction requests are billed separately from S08 summary.
    memory_extract_calls: int = 0
    memory_extract_completed: int = 0
    memory_extract_tokens: int = 0
    memory_extract_usage_known: bool = True
    memory_extract_elapsed: float = 0.0
    tool_calls: int = 0
    tokens: int = 0
    usage_known: bool = True
    output_chars: int = 0
    elapsed: float = 0
    workspace: str | None = None
    workspace_manifest: dict[str, str] = Field(default_factory=dict)
    original_manifest: dict[str, str] = Field(default_factory=dict)
    approved_hash: str | None = None
    committed_hash: str | None = None
    checkpoint_id: str | None = None
    summary: str = ""
    todos: list[TodoItem] = Field(default_factory=list)
    read_progress: dict[str, ReadProgress] = Field(default_factory=dict)
    worker_batches: list[WorkerBatch] = Field(default_factory=list)
    # Direct checkpoints and verified commits record paths only after writing.
    applied_patch_files: dict[str, list[str]] = Field(default_factory=dict)
    # S09 recall selection is a reference, not an embedded copy of the memory.
    recalled_memory_ids: list[str] = Field(default_factory=list)
    memory_support_checked: bool = False
    recalled_memory_revisions: dict[str, str] = Field(default_factory=dict)
    # Trusted original CLI text; @file expansions are never used for extraction.
    memory_original_user_text: str = ""
    agent_continuation: dict[str, Any] | None = None
    # A delegated Patch or a Main Agent Patch with further planned steps does
    # not automatically finish the original task. These flags survive restarts.
    # Human approval applies only the current Patch; later work resumes separately.
    auto_continue_approvals: bool = False
    resume_after_patch_approval: bool = False

    def unresolved_workers(self) -> list[WorkerRecord]:
        return [worker for batch in self.worker_batches for worker in batch.workers
                if worker.required and worker.status != "completed" and not worker.resolution]

    def missing_required_worker_files(self, proposed_files: Iterable[str] = ()) -> list[str]:
        covered = {normcase(path) for files in self.applied_patch_files.values() for path in files}
        covered.update(normcase(path) for path in proposed_files)
        return sorted({path for batch in self.worker_batches for worker in batch.workers if worker.required
                       for path in worker.required_files if normcase(path) not in covered})


class Session(StrictModel):
    session_id: str = Field(default_factory=lambda: uuid4().hex)
    repo: str
    model: str
    mode: Literal["single"] = "single"
    permission: Literal["read-only", "ask", "trusted"] = "ask"
    # Old sessions without this field retain the previous verified-copy semantics.
    edit_mode: Literal["direct", "verified"] = "verified"
    created_at: str = Field(default_factory=now)
    updated_at: str = Field(default_factory=now)
    messages: list[dict[str, Any]] = Field(default_factory=list)
    summary: str = ""
    task: TaskState = Field(default_factory=TaskState)
    shell_requests: dict[str, ShellRequest] = Field(default_factory=dict)
    # None means use global Settings defaults; overrides are session-scoped.
    memory_enabled_override: bool | None = None
    memory_auto_extract_override: bool | None = None


class RunResult(StrictModel):
    status: str
    text: str
    session_id: str
    patch_id: str | None = None
    shell_request_id: str | None = None

    @property
    def exit_code(self) -> int:
        return {"completed": 0, "undone": 0, "cancelled": 130, "approval_required": 3,
                "shell_approval_required": 3, "shell_resolved": 3,
                "verification_failed": 4,
                "applied": 3, "rejected": 3}.get(self.status, 1)
