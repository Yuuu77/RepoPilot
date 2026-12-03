from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from repopilot.core.models import TestResult
from repopilot.core.permissions import Policy


async def stop_process(proc: asyncio.subprocess.Process) -> None:
    if os.name == "nt":
        # taskkill with an argument list also terminates descendants; no shell.
        killer = await asyncio.create_subprocess_exec("taskkill", "/PID", str(proc.pid), "/T", "/F",
                         stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
        await killer.wait()
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    await proc.wait()


async def run_process(args: list[str], cwd: Path, timeout: float, limit: int = 100000,
                      clean_env: bool = False,
                      unset_env: tuple[str, ...] = (),
                      env_overrides: dict[str, str] | None = None) -> tuple[int | None, str, str, bool]:
    env = os.environ.copy()
    env.update(env_overrides or {})
    for name in unset_env:
        env.pop(name, None)
    if clean_env:
        for name in list(env):
            if any(token in name.upper() for token in ("API_KEY", "TOKEN", "SECRET", "PASSWORD")):
                env.pop(name, None)
        env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        env.pop("PYTEST_ADDOPTS", None)
    env["PYTHONIOENCODING"] = "utf-8"
    kwargs = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    proc = await asyncio.create_subprocess_exec(*args, cwd=cwd, env=env,
                   stdin=asyncio.subprocess.DEVNULL,
                   stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, **kwargs)

    async def drain(reader: asyncio.StreamReader) -> str:
        parts, size = [], 0
        while data := await reader.read(8192):
            if size < limit:
                parts.append(data[:limit - size])
            size += len(data)
        return b"".join(parts).decode("utf-8", errors="replace") + ("\n[output truncated]" if size > limit else "")

    stdout = asyncio.create_task(drain(proc.stdout))
    stderr = asyncio.create_task(drain(proc.stderr))
    completion = asyncio.gather(proc.wait(), stdout, stderr)
    timed_out = False
    try:
        await asyncio.wait_for(asyncio.shield(completion), timeout)
    except asyncio.TimeoutError:
        timed_out = True
        await stop_process(proc)
    except asyncio.CancelledError:
        await asyncio.shield(stop_process(proc))
        await asyncio.shield(completion)
        raise
    _, out, err = await completion
    return proc.returncode, out, err, timed_out


async def run_tests(policy: Policy, timeout: float = 120) -> TestResult:
    policy.check("test", "human")
    start = time.monotonic()
    code, out, err, timed_out = await run_process([sys.executable, "-m", "pytest", "-q"],
                                                  policy.root, timeout, clean_env=True)
    return TestResult(success=code == 0 and not timed_out, exit_code=code, stdout=out,
                      stderr=err, duration=time.monotonic() - start, timed_out=timed_out,
                      workspace=str(policy.root))
