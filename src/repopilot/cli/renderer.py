from __future__ import annotations

import re
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.text import Text

from repopilot.cli.diff_view import render_diff
from repopilot.core.events import Event
from repopilot.core.models import PatchProposal, RunResult, ShellRequest


def safe(text: str) -> str:
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text)


def safe_command(text: str) -> str:
    """Retain newlines in reviewed Bash scripts; strip terminal control codes."""
    return re.sub(r"[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f]", "", text)


class Renderer:
    def __init__(self, console: Console | None = None, *, interactive: bool = False,
                 repo_root: str | None = None):
        self.console = console or Console()
        # The one-shot `run` command must retain full approval instructions.
        # Interactive chat can use y/n and keep hashes out of routine output.
        self.interactive = interactive
        self.repo_root = repo_root
        self.last_shell_review_id: str | None = None
        self.last_patch_review_id: str | None = None
        self.last_patch_applied = False
        self.live: Live | None = None
        self.buffer = ""
        self.last_streamed = ""

    def end_stream(self) -> None:
        if self.live:
            self.live.stop()
            self.live = None
            self.last_streamed = self.buffer
            self.buffer = ""

    def _same_directory(self, left: str, right: str) -> bool:
        # Windows paths are case-insensitive and may contain either separator.
        # No filesystem access is needed (or desirable) for display decisions.
        def normalized(path: str) -> str:
            return path.replace("\\", "/").rstrip("/").casefold()
        return normalized(left) == normalized(right)

    def _show_shell_review(self, request_id: str, command: str, cwd: str,
                           reasons: list[str]) -> None:
        if self.interactive and self.last_shell_review_id == request_id:
            return
        self.last_shell_review_id = request_id
        if self.interactive:
            # Never truncate the command being approved: hiding a dangerous
            # suffix would be worse than extra lines of terminal output.
            self.console.print(Text(safe_command("$ " + command), style="yellow"))
            if not self.repo_root or not self._same_directory(cwd, self.repo_root):
                self.console.print(Text(safe("  cwd: " + cwd), style="dim"))
            self.console.print(Text(safe("  Waiting for approval: " + "; ".join(reasons)),
                                    style="yellow"))
            return
        self.console.print(Text(safe("[Shell review] " + command), style="yellow"))
        self.console.print(Text(safe("Working directory: " + cwd)))
        self.console.print(Text(safe("; ".join(reasons))))
        self.console.print(Text("Non-interactive run: use the full request hash in the result to approve later.",
                                style="dim"))

    def show_shell_request(self, request: ShellRequest) -> None:
        """Display a pending request after session restart/resume, before y/n."""
        self._show_shell_review(request.request_id, request.arguments["command"],
                                request.cwd, request.reasons)

    def event(self, event: Event) -> None:
        kind, data = event.kind, event.data
        if kind == "TokenDelta":
            self.buffer += safe(data["text"])
            if not self.live:
                self.live = Live(Markdown(self.buffer), console=self.console, refresh_per_second=12)
                self.live.start()
            else:
                self.live.update(Markdown(self.buffer))
            return
        if kind in {"ModelRetry", "ModelRequestFailed"} and data.get("stream_interrupted"):
            self.buffer = ""
            self.last_streamed = ""
            if self.live:
                self.live.update(Text(""))
        self.end_stream()
        if kind == "TaskStarted":
            self.last_shell_review_id = None
            self.last_patch_review_id = None
            self.last_patch_applied = False
        elif kind == "ToolStarted":
            if self.interactive and data["tool"] == "bash" and event.agent == "Human":
                return  # The original [Coding] bash line is already visible.
            self.console.print(Text(safe(f"[{event.agent}] {data['tool']}…"), style="cyan"))
        elif kind == "ToolCompleted":
            output = data.get("data")
            if isinstance(output, dict) and output.get("approval_required"):
                if not self.interactive:
                    self.console.print(Text("  WAITING FOR HUMAN APPROVAL", style="yellow"))
                return
            if self.interactive and data.get("tool") == "bash":
                success = bool(data.get("success"))
                duration = data.get("duration", 0)
                exit_code = output.get("exit_code") if isinstance(output, dict) else None
                timed_out = bool(output.get("timed_out")) if isinstance(output, dict) else False
                if success:
                    self.console.print(Text(f"  ✓ Bash finished ({duration:.2f}s)", style="green"))
                else:
                    detail = data.get("error") or "Bash command failed."
                    suffix = " (timed out)" if timed_out else (
                        f" (exit={exit_code})" if exit_code is not None else "")
                    self.console.print(Text(safe(f"  FAILED{suffix}: {detail}"), style="red"))
                if isinstance(output, dict):
                    for key, style in (("stdout", None), ("stderr", "yellow")):
                        text = output.get(key)
                        if text:
                            self.console.print(Text(safe_command(str(text)).rstrip("\n"), style=style))
                return
            self.console.print(Text(safe(f"  {'OK' if data['success'] else 'FAILED'} ({data.get('duration', 0):.2f}s)"
                                    + (f"  {data.get('error', '')}" if not data["success"] else ""))))
            if data.get("tool") == "bash" and isinstance(output, dict):
                if "stdout" in output:
                    self.console.print(Text(safe(output["stdout"] + output["stderr"])))
                    self.console.print(Text(f"[Bash] exit={output['exit_code']} • timed_out={output['timed_out']}"))
        elif kind == "ShellApprovalRequested":
            self._show_shell_review(data["request_id"], data["command"],
                                    data["cwd"], data["reasons"])
        elif kind == "ShellApprovalResolved":
            if self.interactive:
                if not data["approved"]:
                    self.console.print(Text("  Rejected — Bash command was not executed.", style="yellow"))
            else:
                self.console.print(Text("[Shell review] " + ("Approved" if data["approved"] else "Rejected")))
        elif kind == "TodosUpdated":
            markers = {"pending": "[ ]", "in_progress": "[>]", "completed": "[x]"}
            for todo in data.get("todos", []):
                status = todo.get("status", "pending")
                self.console.print(Text(safe(f"  {markers.get(status, '[?]')} {todo.get('content', '')}"),
                                        style="dim"))
        elif kind == "WorkerBatchStarted":
            self.console.print(Text(safe(f"[Workers {data['batch_id']}] "
                                        f"{data['count']} jobs, up to {data['concurrency_limit']} at once."),
                                    style="cyan"))
        elif kind == "WorkerStarted":
            label = " ".join(str(data.get("label", "")).split())
            self.console.print(Text(safe(f"[Worker {data['worker_id']}] Started {label}"), style="cyan"))
        elif kind == "AgentContextReportOnly":
            self.console.print(Text(f"[{event.agent}] Context budget reached; "
                                    "answering from existing evidence without tools.",
                                    style="yellow"))
        elif kind == "WorkerCompleted":
            outcome = "Candidate patch ready." if data.get("patch_proposed") else "Report ready."
            self.console.print(Text(safe(f"[Worker {data['worker_id']}] {outcome}"), style="dim"))
        elif kind in {"WorkerFailed", "WorkerCancelled", "WorkerInterrupted"}:
            status = data.get("status", kind.removeprefix("Worker").lower())
            detail = data.get("error") or data.get("error_type")
            suffix = f" ({detail})" if detail else ""
            self.console.print(Text(safe(f"[Worker {data['worker_id']}] {status}{suffix}."), style="yellow"))
        elif kind == "WorkerBatchFinished":
            peak = data.get("max_concurrency", 0)
            self.console.print(Text(safe(f"[Workers {data['batch_id']}] Batch finished. "
                                        f"Peak concurrency {peak}."), style="dim"))
        elif kind == "AgentStarted":
            self.console.print(Text(f"[{event.agent}] Working…", style="cyan"))
        elif kind == "ModelRetry":
            self.console.print(Text(f"[{event.agent}] Model request interrupted. Retrying…", style="yellow"))
        elif kind == "PatchGenerated":
            patch = PatchProposal.model_validate(data["patch"])
            self.last_patch_review_id = patch.patch_id
            render_diff(self.console, patch)
        elif kind == "ApprovalRequested":
            if not self.interactive:
                self.console.print(Text("Patch awaiting approval: enter y/n, or /diff --full to review.",
                                        style="yellow"))
        elif kind == "PatchApplied":
            self.last_patch_applied = True
            if self.interactive:
                self.console.print(Text("  ✓ Changes applied. /undo restores them.", style="green"))
            else:
                self.console.print(Text("Applied to worktree. Checkpoint: " + data["checkpoint_id"] +
                                        " • /undo restores it.", style="green"))
        elif kind == "PatchUndone":
            self.console.print(Text("Files restored from checkpoint: " + data["checkpoint_id"],
                                    style="green"))
        elif kind == "EvidenceFound":
            self.console.print(Text(f"  {data['path']}:{data['start_line']}–{data['end_line']}", style="dim"))
        elif kind == "RetrievalDegraded":
            self.console.print(Text("[RAG] " + data["reason"], style="yellow"))
        elif kind == "TestStarted":
            self.console.print(Text("[Test Runner] Running pytest in approved copy…", style="cyan"))
        elif kind == "TestCompleted":
            self.console.print(Text(safe(data["stdout"] + data["stderr"])))
            self.console.print(Text("[Test Runner] " + ("PASSED" if data["success"] else "FAILED"),
                                    style="green" if data["success"] else "red"))
        elif kind == "TaskPaused":
            self.console.print(Text("Task paused. State saved. Use /continue to resume.",
                                    style="yellow"))
        elif kind in {"TaskFailed", "TaskCancelled"}:
            self.console.print(Text(safe(data.get("error", "Task cancelled; session saved.")), style="red"))

    def result(self, result: RunResult) -> None:
        self.end_stream()
        if self.interactive:
            # The review event and the y/n prompt already provide everything
            # the user needs. Never echo the internal approval hash here.
            if result.status == "shell_approval_required":
                if result.shell_request_id != self.last_shell_review_id:
                    self.console.print(Text("Bash approval pending. Use /shell-requests to review, then y/n.",
                                            style="yellow"))
                return
            if result.status == "approval_required":
                if result.patch_id != self.last_patch_review_id:
                    self.console.print(Text("Patch awaiting approval. Use /diff --full to review, then y/n.",
                                            style="yellow"))
                return
            # PatchApplied already confirmed the action; don't repeat the canned
            # task summary. A model's actual answer must still be shown.
            if result.status == "completed" and self.last_patch_applied and result.text.startswith(
                    "Patch applied to the working directory."):
                return
            if result.text and result.text != self.last_streamed:
                self.console.print(Markdown(safe(result.text)))
            if result.status in {"failed", "cancelled", "verification_failed", "paused"}:
                self.console.print(Text(f"Status: {result.status} • /status for details", style="dim"))
            return
        if result.text and result.text != self.last_streamed:
            self.console.print(Markdown(safe(result.text)))
        self.console.print(Text(f"Status: {result.status} • Session: {result.session_id}", style="dim"))

    def close(self) -> None:
        self.end_stream()
