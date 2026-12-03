from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from repopilot.core.models import now


class Event(BaseModel):
    kind: str
    session_id: str
    agent: str = "Core"
    data: dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=now)


class EventBus:
    """Synchronous observers: database first, presentation second. No fake events."""

    def __init__(self, session_id: str, listeners: list[Callable[[Event], None]]):
        self.session_id = session_id
        self.listeners = listeners

    def emit(self, kind: str, agent: str = "Core", **data: Any) -> None:
        event = Event(kind=kind, session_id=self.session_id, agent=agent, data=data)
        for listener in self.listeners:
            listener(event)
