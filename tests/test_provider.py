import asyncio
import io
import json

import httpx
from openai import AsyncOpenAI
from rich.console import Console

from repopilot.cli.renderer import Renderer
from repopilot.config import Settings
from repopilot.core.llm import OpenAIProvider
from repopilot.core.runtime import Runtime


def provider(transport, stream=True):
    settings = Settings(api_key="test-only", model="test", stream=stream)
    client = OpenAIProvider(settings)
    asyncio.run(client.client.close())
    client.client = AsyncOpenAI(api_key="test-only", base_url="http://provider.test/v1",
                               http_client=httpx.AsyncClient(transport=transport), max_retries=0)
    return client


def test_real_sdk_nonstream_protocol():
    def response(request):
        data = json.loads(request.content)
        assert data["model"] == "test" and "tools" not in data
        assert data["tool_choice"] == "none"
        return httpx.Response(200, json={"id": "r", "object": "chat.completion", "created": 1,
            "model": "test", "choices": [{"index": 0, "finish_reason": "stop", "message":
                {"role": "assistant", "content": "Hello"}}], "usage":
                {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}})
    client = provider(httpx.MockTransport(response), False)

    async def check():
        reply = await client.complete([{"role": "user", "content": "hi"}], [], lambda text: None)
        assert reply.text == "Hello" and reply.tokens == 5
        await client.close()
    asyncio.run(check())


def test_real_sdk_stream_tool_fragments():
    def response(request):
        events = [
            {"choices": [{"index": 0, "delta": {"content": "Reading", "tool_calls": [
                {"index": 0, "id": "call1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":'}}]}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": '"app.py"}'}}]}, "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}},
        ]
        content = "".join("data: " + json.dumps(dict(id="r", object="chat.completion.chunk", created=1, model="test", **e)) + "\n\n" for e in events)
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=content + "data: [DONE]\n\n")
    client = provider(httpx.MockTransport(response))
    deltas = []

    async def check():
        reply = await client.complete(
            [{"role": "user", "content": "read"}],
            [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}],
            deltas.append,
        )
        assert reply.calls[0].name == "read_file"
        assert json.loads(reply.calls[0].arguments) == {"path": "app.py"}
        assert reply.tokens == 7 and deltas == ["Reading"]
        await client.close()
    asyncio.run(check())


def test_model_timeout_comes_from_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("REPOPILOT_MODEL_TIMEOUT_SECONDS", "120")
    client = OpenAIProvider(Settings.load(tmp_path))
    try:
        assert client.client.timeout == 120
    finally:
        asyncio.run(client.close())


def test_markdown_selector_can_set_provider_thinking_without_affecting_agent(repo, tmp_path):
    requests = []

    def response(request):
        data = json.loads(request.content)
        requests.append(data)
        content = "[1]" if data["model"] == "memory-test" else "Completed"
        return httpx.Response(200, json={"id": "response", "object": "chat.completion", "created": 1,
            "model": data["model"], "choices": [{"index": 0, "finish_reason": "stop", "message":
                {"role": "assistant", "content": content}}]})

    client = provider(httpx.MockTransport(response), False)
    settings = Settings(model="test", state_dir=tmp_path / "selector-state",
                        memory_selector_model="memory-test", memory_selector_enable_thinking=False)
    runtime = Runtime(repo, settings, provider=client)
    memory = runtime.memory_store.add(scope="project", repo_id=runtime.memory_repo_id,
                                      kind="project", content="Use pytest.")

    async def check():
        try:
            result = await runtime.run("Which test framework should I use?")
            assert result.status == "completed"
            assert runtime.session.task.recalled_memory_ids == [memory.id]
            assert requests[0]["model"] == "memory-test" and requests[0]["enable_thinking"] is False
            assert requests[1]["model"] == "test" and "enable_thinking" not in requests[1]
        finally:
            await runtime.close()

    asyncio.run(check())


def test_runtime_retries_interrupted_stream_without_replaying_partial_tool(repo, tmp_path):
    def frame(choice):
        chunk = {"id": "r", "object": "chat.completion.chunk", "created": 1,
                 "model": "test", "choices": [choice]}
        return ("data: " + json.dumps(chunk) + "\n\n").encode("utf-8")

    class InterruptedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield frame({"index": 0, "finish_reason": None, "delta": {
                "content": "Discarded preview",
                "tool_calls": [{"index": 0, "id": "partial-call", "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path":'}}],
            }})
            raise httpx.ReadTimeout("stream stopped")

    requests = []
    headers = {"Content-Type": "text/event-stream"}

    def response(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return httpx.Response(200, headers=headers, stream=InterruptedStream())
        recovered = frame({"index": 0, "finish_reason": "stop",
                           "delta": {"content": "Recovered answer"}})
        return httpx.Response(200, headers=headers, content=recovered + b"data: [DONE]\n\n")

    client = provider(httpx.MockTransport(response))
    captured = io.StringIO()
    renderer = Renderer(Console(file=captured, force_terminal=False, width=80))
    events = []

    def listen(event):
        events.append(event)
        renderer.event(event)

    async def check():
        settings = Settings(model="test", state_dir=tmp_path / "timeout-state",
                            memory_enabled=False, max_retries=1)
        runtime = Runtime(repo, settings, provider=client, listener=listen)
        try:
            result = await runtime.run("Answer after retry")
            assert result.status == "completed" and result.text == "Recovered answer"
            assert requests[0] == requests[1]
            assert runtime.session.task.model_calls == 2
            assert runtime.session.task.tool_calls == 0
            assert runtime.session.task.usage_known is False
            assert [m["content"] for m in runtime.session.messages if m["role"] == "assistant"] == [
                "Recovered answer",
            ]
            retry = next(event for event in events if event.kind == "ModelRetry")
            assert retry.data["error_type"] == "ReadTimeout"
            assert retry.data["stream_interrupted"] is True
            assert "Discarded preview" not in captured.getvalue()
            assert "Recovered answer" in captured.getvalue()
        finally:
            await runtime.close()

    asyncio.run(check())
