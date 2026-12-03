import asyncio
import io
import json

import pytest
from prompt_toolkit import PromptSession
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console
from typer.testing import CliRunner

from repopilot.cli import main as cli
from repopilot.cli.commands import dispatch
from repopilot.cli.renderer import Renderer
from repopilot.cli.repl import cancellable
from repopilot.core.events import Event


def test_no_command_launches_chat(monkeypatch):
    called = []
    monkeypatch.setattr(cli, "launch", lambda *args: called.append(args))
    assert CliRunner().invoke(cli.app, []).exit_code == 0
    assert len(called) == 1


def test_json_run_failure_exit_and_no_token_noise(repo, tmp_path, monkeypatch):
    # Settings.load() also reads .env. Empty environment values shadow any
    # developer credentials in that file; this test must never call a real API.
    monkeypatch.setenv("REPOPILOT_API_KEY", "")
    monkeypatch.setenv("REPOPILOT_MODEL", "")
    result = CliRunner().invoke(cli.app, ["run", "hello", "--repo", str(repo), "--state-dir", str(tmp_path / "state"), "--json"])
    assert result.exit_code == 1
    data = json.loads(result.stdout)
    assert data["status"] == "failed"


def test_doctor_never_displays_key(repo, tmp_path, monkeypatch):
    monkeypatch.setenv("REPOPILOT_API_KEY", "NEVER_DISPLAY_THIS")
    monkeypatch.setenv("REPOPILOT_MODEL", "test-model")
    result = CliRunner().invoke(cli.app, ["doctor", "--repo", str(repo), "--state-dir", str(tmp_path / "state")])
    assert result.exit_code == 0
    assert "NEVER_DISPLAY_THIS" not in result.stdout
    assert "conda_repopilot_active" in result.stdout


def test_cancel_key_captures_running_task(runtime_factory):
    ready = asyncio.Event()

    async def slow(messages, tools, on_delta):
        ready.set()
        await asyncio.sleep(30)
    runtime = runtime_factory([slow])

    async def check():
        with create_pipe_input() as pipe:
            prompt = PromptSession(input=pipe, output=DummyOutput())
            running = asyncio.create_task(cancellable(runtime.run("wait"), prompt))
            await ready.wait()
            pipe.send_text("\x03")
            result = await asyncio.wait_for(running, 1)
            assert result.status == "cancelled"
    asyncio.run(check())


@pytest.mark.parametrize("command", ["/approve", "/reject", "/commit", "/resume"])
def test_missing_command_argument_is_clear(runtime_factory, command):
    runtime = runtime_factory()
    with pytest.raises(ValueError, match="Usage:"):
        asyncio.run(dispatch(command, runtime, Renderer(Console(file=io.StringIO()))))


def test_tool_event_renderer_does_not_interpret_markup():
    out = io.StringIO()
    renderer = Renderer(Console(file=out, force_terminal=False))
    renderer.event(Event(kind="ToolStarted", session_id="s", agent="[malicious]", data={"tool": "read_file"}))
    renderer.event(Event(kind="ToolCompleted", session_id="s", data={"tool": "read_file", "success": False,
                    "error": "[red] untrusted \x1b[2J", "duration": 0.1}))
    assert "[red]" in out.getvalue()
    assert "\x1b" not in out.getvalue()


def test_time_and_output_budget(runtime_factory):
    async def slow(messages, tools, on_delta):
        await asyncio.sleep(1)
    runtime = runtime_factory([slow])
    runtime.settings.max_seconds = 0.01
    assert asyncio.run(runtime.run("wait")).status == "failed"
    runtime2 = runtime_factory([__import__("repopilot.core.models", fromlist=["ModelReply"]).ModelReply(text="x" * 2000)])
    runtime2.settings.max_output_chars = 1000
    result = asyncio.run(runtime2.run("long answer"))
    assert result.status == "failed" and "output length" in result.text
