from __future__ import annotations

import asyncio
import json
import os
import shlex
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from repopilot.cli import main as cli
from repopilot.core.models import ModelReply, ToolCall
from repopilot.tools.shell_tools import resolve_bash


@pytest.fixture
def shell_runtime(runtime_factory):
    try:
        resolve_bash()
    except FileNotFoundError:
        pytest.skip("Native Bash is not installed.")
    return runtime_factory(allow_shell=True)


def execute(runtime, command, **kwargs):
    async def run():
        result = await runtime.registry.execute("bash", json.dumps({"command": command, **kwargs}), "Coding")
        # Explicit test-only approval of these developer-owned fixture commands.
        if isinstance(result.data, dict) and result.data.get("approval_required"):
            return await runtime.shell_approvals.approve(result.data["request_id"])
        return result
    return asyncio.run(run())


def python_command(code: str) -> str:
    # Forward slashes are understood by Git Bash and avoid backslash escaping.
    return shlex.quote(Path(sys.executable).as_posix()) + " -c " + shlex.quote(code)


@pytest.mark.parametrize("permission,enabled", [("ask", False), ("trusted", False), ("read-only", True)])
def test_shell_requires_current_invocation_authorization(runtime_factory, permission, enabled):
    runtime = runtime_factory(permission=permission, allow_shell=enabled)
    result = execute(runtime, "printf forbidden > created.txt")
    assert not result.success and "--allow-shell" in result.error
    assert not runtime.policy.path("created.txt").exists()
    assert "bash" not in [t["function"]["name"] for t in runtime.registry.definitions()]


def test_bash_is_visible_when_authorized(shell_runtime):
    assert "bash" in [t["function"]["name"] for t in shell_runtime.registry.definitions()]


def test_pipeline_redirect_multiline_and_utf8(shell_runtime):
    result = execute(shell_runtime, "printf '%s\\n' '你好 world' | cat > '中文 file.txt'\ncat '中文 file.txt'")
    assert result.success and result.data["stdout"] == "你好 world\n"
    assert shell_runtime.policy.read("中文 file.txt") == "你好 world\n"
    assert result.data["exit_code"] == 0


def test_arbitrary_commands_can_modify_sources_and_leave_initial_cwd(shell_runtime, tmp_path):
    target = tmp_path / "outside repository.txt"
    script = "printf updated > app.py\nprintf outside > " + shlex.quote(target.as_posix())
    result = execute(shell_runtime, script)
    assert result.success
    assert shell_runtime.policy.read("app.py") == "updated"
    assert target.read_text() == "outside"


def test_cwd_with_spaces(shell_runtime):
    child = shell_runtime.policy.root / "sub folder"
    child.mkdir()
    result = execute(shell_runtime, "printf '%s' \"$PWD\"", cwd="sub folder")
    assert result.success
    assert Path(result.data["cwd"]) == child


@pytest.mark.parametrize("kwargs", [
    {"command": ""}, {"command": "   "}, {"command": "printf bad\x00"},
    {"command": "echo ok", "timeout": 0}, {"command": "echo ok", "timeout": 301},
    {"command": "echo ok", "output_limit": 1}, {"command": "echo ok", "cwd": "../"},
    {"command": "echo ok", "cwd": "missing"}, {"command": "echo ok", "unknown": True},
])
def test_invalid_inputs_do_not_execute(shell_runtime, kwargs):
    result = asyncio.run(shell_runtime.registry.execute("bash", json.dumps(kwargs), "Coding"))
    assert not result.success and result.error


def test_nonzero_exit_retains_stdout_stderr(shell_runtime):
    result = execute(shell_runtime, "printf output; printf error >&2; exit 7")
    assert not result.success
    assert result.data["exit_code"] == 7
    assert result.data["stdout"] == "output" and result.data["stderr"] == "error"


def test_timeout_returns_partial_output(shell_runtime):
    result = execute(shell_runtime, "printf start; " + python_command("import time; time.sleep(10)"), timeout=0.1)
    assert not result.success and result.data["timed_out"]
    assert result.data["stdout"] == "start"


def test_output_bound_does_not_deadlock(shell_runtime):
    result = execute(shell_runtime, python_command("import sys; sys.stdout.write('x'*200000); sys.stderr.write('y'*200000)"), output_limit=1024)
    assert result.success and result.data["output_truncated"]
    assert len(result.data["stdout"].encode()) < 1100
    assert len(result.data["stderr"].encode()) < 1100


def test_closed_stdin_does_not_steal_cli_input(shell_runtime):
    result = execute(shell_runtime, "read value; printf '%s' \"$?\"")
    assert result.success and result.data["stdout"] == "1"


def test_no_shared_shell_state(shell_runtime):
    assert execute(shell_runtime, "export REPOPILOT_TEST_LOCAL=value").success
    result = execute(shell_runtime, "printf '%s' \"${REPOPILOT_TEST_LOCAL-unset}\"")
    assert result.data["stdout"] == "unset"


def test_bash_env_and_api_key_are_not_inherited(shell_runtime, tmp_path, monkeypatch):
    startup = tmp_path / "startup.sh"
    startup.write_text("printf startup-was-loaded\n")
    monkeypatch.setenv("BASH_ENV", str(startup))
    monkeypatch.setenv("REPOPILOT_API_KEY", "secret-not-for-child")
    result = execute(shell_runtime, "printf '%s' \"${REPOPILOT_API_KEY-unset}\"")
    assert result.data["stdout"] == "unset"


def test_shell_invalidates_index_even_on_failed_mutation(shell_runtime):
    asyncio.run(shell_runtime.index.build())
    result = execute(shell_runtime, "printf modified > app.py; exit 1")
    assert not result.success
    assert shell_runtime.index.data["invalidated"]


def test_agent_calls_real_bash_and_records_trace(shell_runtime):
    runtime = shell_runtime
    runtime.provider.replies = [
        ModelReply(calls=[ToolCall(id="shell-call", name="bash", arguments='{"command":"printf agent-output"}')]),
        ModelReply(text="Command completed"),
    ]
    result = asyncio.run(runtime.run("Run a command"))
    assert result.status == "completed"
    assert any(t["function"]["name"] == "bash" for t in runtime.provider.requests[0][1])
    assert "agent-output" in runtime.provider.requests[1][0][-1]["content"]
    events = runtime.store.events(runtime.session.session_id)
    assert any(e["kind"] == "ToolCompleted" and e["data"]["tool"] == "bash" for e in events)


def test_cancel_stops_normal_child_process(shell_runtime, tmp_path):
    marker = tmp_path / "should-not-exist.txt"
    code = f"import time; from pathlib import Path; time.sleep(0.3); Path({str(marker)!r}).write_text('leaked')"

    async def check():
        pending = await shell_runtime.registry.execute("bash", json.dumps({"command": python_command(code)}), "Coding")
        task = asyncio.create_task(shell_runtime.shell_approvals.approve(pending.data["request_id"]))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
        await asyncio.sleep(0.4)
        assert not marker.exists()
    asyncio.run(check())


def test_resume_does_not_restore_shell_authority(runtime_factory):
    runtime = runtime_factory(allow_shell=True)
    sid = runtime.session.session_id
    runtime.policy.allow_shell = False
    runtime.resume_session(sid)
    assert not execute(runtime, "printf blocked").success


def test_missing_or_relative_explicit_bash_path():
    with pytest.raises(ValueError):
        resolve_bash("relative/bash")
    with pytest.raises(FileNotFoundError):
        resolve_bash(str(Path.cwd() / "does-not-exist-bash"))


def test_windows_git_bash_discovery_and_wsl_rejection(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from repopilot.tools import shell_tools
    candidate = tmp_path / "Git" / "bin" / "bash.exe"
    candidate.parent.mkdir(parents=True)
    candidate.write_bytes(b"test executable placeholder")
    monkeypatch.setattr(shell_tools, "os", SimpleNamespace(name="nt", environ={"ProgramFiles": str(tmp_path)}))
    monkeypatch.setattr(shell_tools.shutil, "which", lambda name: None)
    assert resolve_bash() == str(candidate.resolve())
    candidate.unlink()
    wsl = tmp_path / "System32" / "bash.exe"
    wsl.parent.mkdir()
    wsl.write_bytes(b"launcher placeholder")
    monkeypatch.setattr(shell_tools.shutil, "which", lambda name: str(wsl) if name == "bash" else None)
    with pytest.raises(FileNotFoundError):
        resolve_bash()


def test_cli_shell_option_reaches_runtime(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "launch", lambda *args: calls.append(args))
    assert CliRunner().invoke(cli.app, ["chat", "--allow-shell"]).exit_code == 0
    assert calls[-1][-1] is True
    assert CliRunner().invoke(cli.app, ["--allow-shell"]).exit_code == 0
    assert calls[-1][-1] is True


def test_bash_slash_command_does_not_need_a_model(shell_runtime):
    import io
    from rich.console import Console
    from repopilot.cli.commands import dispatch
    from repopilot.cli.renderer import Renderer
    renderer = Renderer(Console(file=io.StringIO()))
    assert asyncio.run(dispatch("/bash printf slash-output > manual.txt", shell_runtime, renderer))
    assert shell_runtime.policy.read("manual.txt") == "slash-output"
    assert not shell_runtime.provider.requests


def test_repository_line_count_pipeline_runs_without_human_approval(shell_runtime):
    """Safe read-only find + wc + sort must not pause the Agent."""
    root = shell_runtime.policy.root
    (root / "src").mkdir(exist_ok=True)
    (root / "src" / "a.py").write_text("a\nb\n", encoding="utf-8")
    command = 'find src -name "*.py" -type f -exec wc -l {} + | sort -rn'
    result = asyncio.run(shell_runtime.registry.execute(
        "bash", json.dumps({"command": command}), "Coding"))
    assert result.success and not result.data.get("approval_required")
    assert "a.py" in result.data["stdout"]
    assert not shell_runtime.session.shell_requests
