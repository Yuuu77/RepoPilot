"""Interactive y/n shell approval uses the existing checked /approve-shell path."""
from __future__ import annotations

import asyncio
import io
import json
from contextlib import nullcontext

import pytest
from rich.console import Console

from repopilot.cli.commands import dispatch
from repopilot.cli.renderer import Renderer
from repopilot.cli.repl import pending_shell_requests, repl, shell_reply_command
from repopilot.core.models import ModelReply, ToolCall


def queue_shell(runtime, command: str) -> str:
    response = asyncio.run(runtime.registry.execute(
        "bash", json.dumps({"command": command}), "Coding"))
    assert response.data["approval_required"]
    return response.data["request_id"]


class NoKeyInput:
    """The test prompt never receives keys while a task is in progress."""
    def raw_mode(self):
        return nullcontext()

    def attach(self, callback):
        return nullcontext()


class SequencePrompt:
    def __init__(self, *lines: str):
        self.lines = iter(lines)
        self.labels = []
        self.input = NoKeyInput()

    async def prompt_async(self, label: str):
        self.labels.append(label)
        return next(self.lines)


def test_single_request_y_routes_to_real_checked_approval(runtime_factory):
    runtime = runtime_factory(allow_shell=True)
    request_id = queue_shell(runtime, "rm app.py")
    assert [r.request_id for r in pending_shell_requests(runtime)] == [request_id]
    assert shell_reply_command("y", runtime) == f"/approve-shell {request_id}"
    assert shell_reply_command("Y", runtime) == f"/approve-shell {request_id}"
    renderer = Renderer(Console(file=io.StringIO()))
    asyncio.run(dispatch(shell_reply_command("y", runtime), runtime, renderer))
    assert not runtime.policy.path("app.py").exists()
    assert runtime.session.shell_requests[request_id].state == "completed"
    # No new command execution is authorized by an old y.
    assert shell_reply_command("y", runtime) is None


def test_single_request_n_rejects_without_execution(runtime_factory):
    runtime = runtime_factory(allow_shell=True)
    request_id = queue_shell(runtime, "rm app.py")
    assert shell_reply_command("n", runtime) == f"/reject-shell {request_id}"
    assert shell_reply_command("N", runtime) == f"/reject-shell {request_id}"
    renderer = Renderer(Console(file=io.StringIO()))
    asyncio.run(dispatch(shell_reply_command("n", runtime), runtime, renderer))
    assert runtime.policy.path("app.py").exists()
    assert runtime.session.shell_requests[request_id].state == "rejected"


def test_y_n_never_selects_ambiguous_approvals(runtime_factory):
    runtime = runtime_factory(allow_shell=True)
    first = queue_shell(runtime, "rm app.py")
    second = queue_shell(runtime, "eval 'printf yes > marker.txt'")
    assert first != second
    for answer in ("y", "n", "Y", "N"):
        with pytest.raises(ValueError, match="Multiple shell requests"):
            shell_reply_command(answer, runtime)
    assert runtime.policy.path("app.py").exists()
    assert all(r.state == "pending" for r in runtime.session.shell_requests.values())


def test_no_pending_y_n_are_not_interpreted_as_authorization(runtime_factory):
    runtime = runtime_factory(allow_shell=True)
    assert shell_reply_command("y", runtime) is None
    assert shell_reply_command("n", runtime) is None
    assert shell_reply_command("yes", runtime) is None


def test_agent_y_prompt_approves_and_resumes(runtime_factory):
    runtime = runtime_factory([
        ModelReply(calls=[ToolCall(id="danger", name="bash", arguments='{"command":"rm app.py"}')]),
        ModelReply(text="Command executed after explicit approval"),
    ], allow_shell=True)
    prompt = SequencePrompt("Remove app.py", "y", "/exit")
    output = io.StringIO()
    asyncio.run(repl(runtime, Renderer(Console(file=output)), prompt))
    assert "Approve pending Bash? [y/n]" in prompt.labels[1]
    assert "rm app.py" in output.getvalue()
    assert "/approve-shell" not in output.getvalue()
    assert "Status: shell_approval_required" not in output.getvalue()
    assert runtime.session.task.status == "completed"
    assert not runtime.policy.path("app.py").exists()


def test_direct_bash_n_prompt_rejects_without_running(runtime_factory):
    runtime = runtime_factory(allow_shell=True)
    prompt = SequencePrompt("/bash rm app.py", "n", "/exit")
    asyncio.run(repl(runtime, Renderer(Console(file=io.StringIO())), prompt))
    assert "Approve pending Bash? [y/n]" in prompt.labels[1]
    assert runtime.policy.path("app.py").exists()
    assert list(runtime.session.shell_requests.values())[0].state == "rejected"


def test_non_approval_text_does_not_start_new_agent_during_review(runtime_factory):
    runtime = runtime_factory(allow_shell=True)
    prompt = SequencePrompt("/bash rm app.py", "please do it", "n", "/exit")
    output = io.StringIO()
    asyncio.run(repl(runtime, Renderer(Console(file=output)), prompt))
    assert "waiting for approval" in output.getvalue().lower()
    assert runtime.policy.path("app.py").exists()
    assert not runtime.provider.requests


def test_restored_pending_shell_is_shown_before_quick_approval(runtime_factory):
    runtime = runtime_factory(allow_shell=True)
    request_id = queue_shell(runtime, "rm app.py")
    prompt = SequencePrompt("n", "/exit")
    output = io.StringIO()
    asyncio.run(repl(runtime, Renderer(Console(file=output)), prompt))
    assert "$ rm app.py" in output.getvalue()
    assert request_id not in output.getvalue()
    assert "Approve pending Bash? [y/n]" in prompt.labels[0]
    assert runtime.session.shell_requests[request_id].state == "rejected"
    assert runtime.policy.path("app.py").exists()
