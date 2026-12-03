from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from repopilot.core.events import EventBus
from repopilot.core.models import ToolResult
from repopilot.core.permissions import Policy


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: type[BaseModel]
    permission_level: str
    handler: Callable[[BaseModel], Awaitable[Any]]
    timeout: float = 30


class ToolRegistry:
    def __init__(self, policy: Policy, bus: EventBus):
        self.policy, self.bus = policy, bus
        self.tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self.tools:
            raise ValueError(f"Duplicate tool: {tool.name}")
        self.tools[tool.name] = tool

    def definitions(self, allowed: set[str] | None = None) -> list[dict]:
        return [{"type": "function", "function": {"name": t.name, "description": t.description,
                 "parameters": t.input_schema.model_json_schema()}} for t in self.tools.values()
                if t.permission_level != "human"
                and (t.permission_level != "shell" or (self.policy.allow_shell and self.policy.mode != "read-only"))
                and (allowed is None or t.name in allowed)]

    async def execute(self, name: str, arguments: str, agent: str,
                      allowed: set[str] | None = None, actor: str = "model") -> ToolResult:
        started = time.monotonic()
        self.bus.emit("ToolStarted", agent, tool=name, arguments=arguments[:20000],
                      arguments_truncated=len(arguments) > 20000)
        try:
            if len(arguments) > 1_000_000:
                raise ValueError("Tool arguments exceed size limit.")
            tool = self.tools[name]
            if allowed is not None and name not in allowed:
                raise PermissionError("Tool unavailable for this agent.")
            self.policy.check(tool.permission_level, actor)
            parsed = tool.input_schema.model_validate(json.loads(arguments), strict=True)
            data = await asyncio.wait_for(tool.handler(parsed), tool.timeout)
            result = data if isinstance(data, ToolResult) else ToolResult(success=True, data=data)
        except asyncio.CancelledError:
            self.bus.emit("ToolCompleted", agent, tool=name, success=False, error="Cancelled")
            raise
        except Exception as error:
            result = ToolResult(success=False, error=f"{type(error).__name__}: {error}"[:2000])
        result.duration = time.monotonic() - started
        self.bus.emit("ToolCompleted", agent, tool=name, **result.model_dump())
        return result
