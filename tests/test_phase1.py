import asyncio
import io

from prompt_toolkit import PromptSession
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console
from typer.testing import CliRunner

from repopilot.cli.commands import dispatch
from repopilot.cli.completion import RepoCompleter
from repopilot.cli.main import app
from repopilot.cli.renderer import Renderer
from repopilot.cli.repl import repl
from repopilot.core.models import ModelReply
from prompt_toolkit.document import Document


def test_help_entrypoint():
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ["chat", "run", "doctor", "index", "sessions"]:
        assert command in result.stdout


def test_completion(runtime_factory):
    runtime = runtime_factory()
    completer = RepoCompleter(runtime.policy)
    assert "/status" in [c.text for c in completer.get_completions(Document("/st"), None)]
    assert "app.py" in [c.text for c in completer.get_completions(Document("@ap"), None)]


def test_multiturn_and_stream(runtime_factory):
    events = []
    runtime = runtime_factory([ModelReply(text="first"), ModelReply(text="second")], listener=events.append)

    async def check():
        assert (await runtime.run("hello")).status == "completed"
        assert (await runtime.run("again")).text == "second"
    asyncio.run(check())
    assert len(runtime.session.messages) == 4
    assert any(e.kind == "TokenDelta" and e.data["text"] == "first" for e in events)
    assert runtime.provider.requests[1][0][-1]["content"] == "again"


def test_model_failure(runtime_factory):
    runtime = runtime_factory([ValueError("bad provider")])
    result = asyncio.run(runtime.run("hello"))
    assert result.status == "failed"
    assert "Model request failed" in result.text


def test_commands(runtime_factory):
    runtime = runtime_factory()
    renderer = Renderer(Console(file=io.StringIO()))

    async def check():
        for command in ["/help", "/model new-model", "/status", "/agents", "/mode single", "/sessions", "/history"]:
            assert await dispatch(command, runtime, renderer)
        assert runtime.settings.model == "new-model"
        assert not await dispatch("/exit", runtime, renderer)
    asyncio.run(check())


def test_repl_exit(runtime_factory):
    runtime = runtime_factory()
    renderer = Renderer(Console(file=io.StringIO()))

    async def check():
        with create_pipe_input() as pipe:
            prompt = PromptSession(input=pipe, output=DummyOutput())
            pipe.send_text("/help\n/exit\n")
            await repl(runtime, renderer, prompt)
    asyncio.run(check())
    assert runtime.provider.closed


def test_cancel_keeps_session(runtime_factory):
    async def slow(messages, tools, on_delta):
        await asyncio.sleep(30)
    runtime = runtime_factory([slow])

    async def check():
        task = asyncio.create_task(runtime.run("wait"))
        await asyncio.sleep(0.01)
        task.cancel()
        result = await task
        assert result.status == "cancelled"
        assert runtime.store.load(runtime.session.session_id).task.status == "cancelled"
    asyncio.run(check())
