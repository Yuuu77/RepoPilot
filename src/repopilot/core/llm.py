from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from httpx import TimeoutException
from openai import AsyncOpenAI

from repopilot.config import Settings
from repopilot.core.models import ModelReply, ToolCall


def is_retryable_model_error(error: Exception) -> bool:
    # Streaming reads may raise the HTTPX exception directly, after the SDK
    # has already returned a stream object to the caller.
    return isinstance(error, TimeoutException) or type(error).__name__ in {
        "APIConnectionError", "APITimeoutError", "RateLimitError", "InternalServerError",
    }


class Provider(Protocol):
    async def complete(self, messages: list[dict[str, Any]], tools: list[dict],
                       on_delta: Callable[[str], None]) -> ModelReply: ...
    async def close(self) -> None: ...


class OpenAIProvider:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = AsyncOpenAI(api_key=settings.api_key.get_secret_value() or "unconfigured",
                                  base_url=settings.base_url, max_retries=0,
                                  timeout=settings.model_timeout_seconds)

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict],
                       on_delta: Callable[[str], None], *, model: str | None = None,
                       extra_body: dict[str, Any] | None = None) -> ModelReply:
        self.settings.require_model()
        kwargs: dict[str, Any] = dict(model=model or self.settings.model, messages=messages,
                                      max_tokens=4096)
        if extra_body:
            kwargs["extra_body"] = extra_body
        if tools:
            kwargs["tools"] = tools
        else:
            # Some OpenAI-compatible gateways may keep suggesting tools after
            # earlier tool-call turns. Explicitly disallow calls for report-only
            # requests; the caller must still reject unexpected tool_calls.
            kwargs["tool_choice"] = "none"
        if not self.settings.stream:
            response = await self.client.chat.completions.create(**kwargs)
            choice = response.choices[0]
            msg = choice.message
            return ModelReply(text=msg.content or "", calls=[
                ToolCall(id=c.id, name=c.function.name, arguments=c.function.arguments)
                for c in (msg.tool_calls or [])],
                tokens=response.usage.total_tokens if response.usage else None,
                input_tokens=response.usage.prompt_tokens if response.usage else None,
                output_tokens=response.usage.completion_tokens if response.usage else None,
                finish_reason=choice.finish_reason or "stop")
        stream = await self.client.chat.completions.create(**kwargs, stream=True,
                                                         stream_options={"include_usage": True})
        text_parts: list[str] = []
        calls: dict[int, dict[str, str]] = {}
        tokens = None
        input_tokens = None
        output_tokens = None
        finish = "stop"
        try:
            async for chunk in stream:
                if chunk.usage:
                    tokens = chunk.usage.total_tokens
                    input_tokens = chunk.usage.prompt_tokens
                    output_tokens = chunk.usage.completion_tokens
                for choice in chunk.choices:
                    if choice.finish_reason:
                        finish = choice.finish_reason
                    delta = choice.delta
                    if delta.content:
                        text_parts.append(delta.content)
                        on_delta(delta.content)
                    for call in delta.tool_calls or []:
                        item = calls.setdefault(call.index, {"id": "", "name": "", "arguments": ""})
                        if call.id:
                            item["id"] = call.id
                        if call.function:
                            item["name"] += call.function.name or ""
                            item["arguments"] += call.function.arguments or ""
                            if len(item["arguments"]) > 1_000_000:
                                raise ValueError("Tool arguments exceed size limit.")
        finally:
            await stream.close()
        return ModelReply(text="".join(text_parts),
                          calls=[ToolCall(**calls[i]) for i in sorted(calls)],
                          tokens=tokens, input_tokens=input_tokens,
                          output_tokens=output_tokens, finish_reason=finish)

    async def close(self) -> None:
        await self.client.close()
