from __future__ import annotations

import asyncio
import hashlib
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

from repopilot.core.models import ShellRequest, ToolResult
from repopilot.core.shell_policy import POLICY_VERSION, review_shell

if TYPE_CHECKING:
    from repopilot.core.runtime import Runtime


class ShellApprovalRequired(RuntimeError):
    def __init__(self, request_id: str):
        self.request_id = request_id
        super().__init__(f"Shell approval required: {request_id}")


def request_hash(request: ShellRequest) -> str:
    data = {"arguments": request.arguments, "cwd": request.cwd, "repo": request.repo,
            "shell": request.shell, "policy_version": request.policy_version,
            "session_id": request.session_id, "nonce": request.nonce, "reasons": request.reasons}
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode()).hexdigest()


class ShellApprovals:
    def __init__(self, runtime: Runtime, runner):
        self.runtime, self.runner = runtime, runner

    def queue(self, arguments: dict, cwd: Path, shell: str, reasons: tuple[str, ...]) -> ToolResult:
        request = ShellRequest(request_id="", arguments=arguments, cwd=str(cwd),
                               repo=self.runtime.session.repo, shell=shell,
                               policy_version=POLICY_VERSION, reasons=list(reasons),
                               session_id=self.runtime.session.session_id)
        # Reuse a pending review; a new invocation after resolution gets a fresh
        # nonce, so completed approvals cannot authorize another execution.
        existing = next((r for r in self.runtime.session.shell_requests.values()
                         if r.state == "pending" and r.arguments == arguments and r.cwd == str(cwd)
                         and r.shell == shell and r.policy_version == POLICY_VERSION), None)
        if existing:
            request = existing
        else:
            request.request_id = request_hash(request)
        self.runtime.session.shell_requests[request.request_id] = request
        self.runtime.persist()
        self.runtime.bus.emit("ShellApprovalRequested", request_id=request.request_id,
                              command=arguments["command"], cwd=request.cwd, reasons=request.reasons)
        return ToolResult(success=False, error="Waiting for human shell approval.",
                          data={"approval_required": True, "request_id": request.request_id,
                                "command": arguments["command"], "cwd": request.cwd, "reasons": request.reasons})

    def get(self, request_id: str) -> ShellRequest:
        request = self.runtime.session.shell_requests.get(request_id)
        if not request:
            raise ValueError("Unknown shell request; use /shell-requests.")
        if request_hash(request) != request_id:
            raise PermissionError("Shell request changed; approval hash is no longer valid.")
        return request

    def resolve_continuation(self, request_id: str, result: ToolResult) -> None:
        task = self.runtime.session.task
        continuation = task.agent_continuation
        if continuation and continuation["request_id"] == request_id:
            messages = self.runtime.session.messages
            for message in messages:
                if message.get("tool_call_id") == continuation["tool_call_id"]:
                    message["content"] = result.model_dump_json()
            task.status = "shell_resolved"
            task.summary = "Shell request resolved. /continue resumes the paused agent."

    async def approve(self, request_id: str) -> ToolResult:
        self.runtime.policy.check("shell", "human")
        request = self.get(request_id)
        if request.state == "completed" and request.result:
            return request.result  # Inspect saved output, never rerun.
        if request.state != "pending":
            raise PermissionError("Request is no longer pending; it will not be executed again.")
        if (request.policy_version != POLICY_VERSION or request.repo != self.runtime.session.repo
                or request.session_id != self.runtime.session.session_id):
            raise PermissionError("Shell policy or repository changed; submit a new request.")
        cwd = self.runtime.policy.path(request.arguments["cwd"])
        if str(cwd) != request.cwd:
            raise PermissionError("Working directory changed since review.")
        decision = review_shell(request.arguments["command"], cwd, self.runtime.policy.root,
                                patch_only_files=self.runtime.session.edit_mode == "direct")
        if decision.action == "deny":
            raise PermissionError("Deny-list rules cannot be overridden: " + "; ".join(decision.reasons))
        from repopilot.tools.shell_tools import BashInput, resolve_bash
        if resolve_bash(self.runtime.settings.bash_path) != request.shell:
            raise PermissionError("Bash executable changed since review; submit a new request.")
        args = BashInput.model_validate(request.arguments, strict=True)
        continuation = self.runtime.session.task.agent_continuation
        continuing = bool(continuation and continuation["request_id"] == request_id)
        if continuing:
            remaining = self.runtime.settings.max_seconds - self.runtime.session.task.elapsed
            if remaining <= 0:
                raise PermissionError("Task time budget exhausted; command was not executed.")
            args = args.model_copy(update={"timeout": min(args.timeout, remaining)})
        request.state = "running"
        self.runtime.persist()  # A crash leaves 'running'; recovery never replays it.
        self.runtime.bus.emit("ShellApprovalResolved", request_id=request_id, approved=True)
        self.runtime.bus.emit("ToolStarted", "Human", tool="bash", arguments=json.dumps(request.arguments))
        started = time.monotonic()
        try:
            result = await self.runner(args, cwd, request.shell)
            request.state, request.result = "completed", result
        except asyncio.CancelledError:
            if continuing:
                self.runtime.session.task.elapsed += time.monotonic() - started
            request.state = "cancelled"
            request.result = ToolResult(success=False, error="Approved shell command was cancelled; inspect possible side effects.")
            self.resolve_continuation(request_id, request.result)
            self.runtime.persist()
            self.runtime.bus.emit("ToolCompleted", "Human", tool="bash", **request.result.model_dump())
            raise
        except Exception as error:
            request.state = "failed"
            result = ToolResult(success=False, error=f"{type(error).__name__}: {error}"[:2000])
            request.result = result
        if continuing:
            self.runtime.session.task.elapsed += time.monotonic() - started
        self.resolve_continuation(request_id, result)
        self.runtime.persist()
        self.runtime.bus.emit("ToolCompleted", "Human", tool="bash", **result.model_dump())
        return result

    def reject(self, request_id: str) -> ToolResult:
        request = self.get(request_id)
        if request.state != "pending":
            raise PermissionError("Request is no longer pending.")
        result = ToolResult(success=False, error="User rejected the shell command.",
                            data={"request_id": request_id, "rejected": True})
        request.state, request.result = "rejected", result
        self.resolve_continuation(request_id, result)
        self.runtime.persist()
        self.runtime.bus.emit("ShellApprovalResolved", request_id=request_id, approved=False)
        return result
