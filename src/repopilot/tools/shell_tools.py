from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import Field

from repopilot.core.models import StrictModel, ToolResult
from repopilot.core.tool_registry import Tool
from repopilot.core.shell_policy import review_shell
from repopilot.core.shell_approval import ShellApprovals
from repopilot.tools.test_tools import run_process

if TYPE_CHECKING:
    from repopilot.core.runtime import Runtime


class BashInput(StrictModel):
    command: str = Field(min_length=1, max_length=20000)
    cwd: str = "."
    timeout: float = Field(default=60, ge=0.1, le=300)
    output_limit: int = Field(default=20000, ge=1024, le=100000)


def resolve_bash(configured: str = "") -> str:
    """Find native Bash; on Windows prefer Git Bash over the WSL launcher."""
    candidates: list[Path] = []
    if configured:
        path = Path(configured).expanduser()
        if not path.is_absolute():
            raise ValueError("REPOPILOT_BASH_PATH must be an absolute executable path.")
        candidates.append(path)
    else:
        if os.name == "nt":
            git = shutil.which("git")
            roots = [Path(git).parent.parent] if git else []
            roots.extend(Path(base) / "Git" for key in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA")
                         if (base := os.environ.get(key)))
            for root in roots:
                candidates.extend([root / "bin" / "bash.exe", root / "usr" / "bin" / "bash.exe"])
        discovered = shutil.which("bash")
        if discovered:
            candidates.append(Path(discovered))
    for path in candidates:
        if os.name == "nt" and path.parent.name.casefold() in {"system32", "sysnative"}:
            continue
        if path.is_file() and (os.name == "nt" or os.access(path, os.X_OK)):
            return str(path.resolve())
    raise FileNotFoundError("Native Bash not found. Install Git Bash on Windows or set REPOPILOT_BASH_PATH.")


def install_bash_tool(runtime: Runtime) -> None:
    async def execute(args: BashInput, cwd: Path, executable: str) -> ToolResult:
        environment: dict[str, str] = {}
        if os.name == "nt":
            parent = Path(executable).parent
            root = parent.parent.parent if parent.parent.name == "usr" else parent.parent
            extra = [str(p) for p in (root / "usr" / "bin", parent) if p.is_dir()]
            # Keep the activated Conda PATH first; add native Git Bash utilities.
            environment["PATH"] = os.pathsep.join([os.environ.get("PATH", ""), *extra])
        started = time.monotonic()
        try:
            code, out, err, timed_out = await run_process(
                [executable, "--noprofile", "--norc", "-c", args.command],
                cwd, args.timeout, limit=args.output_limit,
                unset_env=("BASH_ENV", "ENV", "REPOPILOT_API_KEY"),
                env_overrides=environment,
            )
        finally:
            # Commands may mutate sources even on failure or cancellation.
            runtime.index.invalidate()
        data = {"command": args.command, "cwd": str(cwd), "shell": executable,
                "exit_code": code, "stdout": out, "stderr": err,
                "timed_out": timed_out, "duration": time.monotonic() - started,
                "output_truncated": out.endswith("[output truncated]") or err.endswith("[output truncated]")}
        error = "Bash command timed out." if timed_out else f"Bash exited with code {code}." if code != 0 else None
        return ToolResult(success=error is None, data=data, error=error, duration=data["duration"])

    runtime.shell_approvals = ShellApprovals(runtime, execute)

    async def bash(args: BashInput) -> ToolResult:
        runtime.policy.check("shell", "model")
        if not args.command.strip() or "\x00" in args.command:
            raise ValueError("Command must contain non-whitespace text and no NUL character.")
        cwd = runtime.policy.path(args.cwd)
        if not cwd.is_dir():
            raise ValueError("Bash cwd must be an existing repository directory.")
        decision = review_shell(args.command, cwd, runtime.policy.root,
                                patch_only_files=runtime.session.edit_mode == "direct")
        runtime.bus.emit("ShellPolicyChecked", action=decision.action, reasons=list(decision.reasons))
        if decision.action == "deny":
            return ToolResult(success=False, error="Shell command forbidden: " + "; ".join(decision.reasons),
                              data={"denied": True, "reasons": list(decision.reasons)})
        executable = resolve_bash(runtime.settings.bash_path)
        if decision.action == "approve":
            return runtime.shell_approvals.queue(args.model_dump(), cwd, executable, decision.reasons)
        return await execute(args, cwd, executable)

    runtime.registry.register(Tool(
        "bash", "Execute arbitrary non-interactive Bash commands, pipes, redirects and scripts. "
        "Requires --allow-shell. Deny-listed commands are blocked; sensitive or opaque commands pause for human approval. "
        "In direct-edit mode, known file-mutating shell patterns are forbidden: "
        "use write_file/edit_file/delete_file/generate_patch for undoable changes. "
        "Other approved commands may still have side effects with OS user permissions. "
        "cwd is the initial repository directory, not a sandbox. Calls do not share shell state.",
        BashInput, "shell", bash, timeout=315,
    ))
