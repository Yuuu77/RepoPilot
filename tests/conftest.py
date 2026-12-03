from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from repopilot.config import Settings
from repopilot.core.models import ModelReply, ToolCall
from repopilot.core.runtime import Runtime


class ScriptedProvider:
    """Explicit test double. Never selected by the production CLI."""
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        self.closed = False

    async def complete(self, messages, tools, on_delta):
        self.requests.append((messages.copy(), tools))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if callable(reply):
            return await reply(messages, tools, on_delta)
        on_delta(reply.text)
        return reply

    async def close(self):
        self.closed = True


def submit_worker_changes(staged: ModelReply) -> ModelReply:
    submit = ToolCall(id="submit_worker", name="submit_worker_patch",
                      arguments='{"rationale": "Submit the completed repair."}')
    return staged.model_copy(update={"calls": [*staged.calls, submit]})


@pytest.fixture
def repo(tmp_path):
    path = tmp_path / "中文 repository"
    path.mkdir()
    (path / "app.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    return path


@pytest.fixture
def runtime_factory(repo, tmp_path):
    runtimes = []

    def create(replies=(), **kwargs):
        edit_mode = kwargs.pop("edit_mode", "verified")
        settings = Settings(state_dir=tmp_path / "state", model="test-model", max_seconds=10,
                            edit_mode=edit_mode)  # Historical tests cover the opt-in verified workflow.
        runtime = Runtime(repo, settings, provider=ScriptedProvider(replies), **kwargs)
        runtimes.append(runtime)
        return runtime
    yield create
    for runtime in runtimes:
        if not runtime.provider.closed:
            asyncio.run(runtime.close())
