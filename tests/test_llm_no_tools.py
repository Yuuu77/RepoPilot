"""OpenAI-compatible no-tools requests must explicitly disallow function calls."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from repopilot.config import Settings
from pydantic import SecretStr
from repopilot.core.llm import OpenAIProvider


def test_provider_explicitly_disables_tools_in_nonstreaming_request():
    captured = []

    async def create(**kwargs):
        captured.append(kwargs)
        message = SimpleNamespace(content="Short report", tool_calls=[])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=None,
        )

    provider = OpenAIProvider(Settings(model="test-model", api_key=SecretStr("test-key"), stream=False))
    provider.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    reply = asyncio.run(provider.complete([{"role": "user", "content": "Report."}], [], lambda text: None))
    assert reply.text == "Short report"
    assert captured[0]["tool_choice"] == "none"
    assert "tools" not in captured[0]


def test_provider_preserves_tool_access_when_tools_offered():
    captured = []

    async def create(**kwargs):
        captured.append(kwargs)
        message = SimpleNamespace(content="Ok", tool_calls=[])
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None)

    provider = OpenAIProvider(Settings(model="test-model", api_key=SecretStr("test-key"), stream=False))
    provider.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    async def execute():
        await provider.complete([{"role": "user", "content": "Read a file."}],
                                [{"type": "function", "function": {"name": "read_file"}}],
                                lambda text: None)
    asyncio.run(execute())
    assert "tools" in captured[0]
    assert "tool_choice" not in captured[0]


def test_provider_explicitly_disables_tools_in_streaming_request():
    captured = []
    class Stream:
        def __aiter__(self):
            async def items():
                yield SimpleNamespace(
                    usage=None,
                    choices=[SimpleNamespace(finish_reason="stop", delta=SimpleNamespace(content="Report.", tool_calls=[]))]
                )
            return items()
        async def close(self):
            pass
    async def create(**kwargs):
        captured.append(kwargs)
        return Stream()

    provider = OpenAIProvider(Settings(model="test-model", api_key=SecretStr("test-key"), stream=True))
    provider.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    chunks = []
    reply = asyncio.run(provider.complete([{"role": "user", "content": "Report."}], [], chunks.append))
    assert reply.text == "Report."
    assert chunks == ["Report."]
    assert captured[0]["tool_choice"] == "none"
    assert "tools" not in captured[0]
