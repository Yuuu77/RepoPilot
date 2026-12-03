"""Explicit, bounded long-term memory records (not S10 Todo state)."""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import Field, field_validator, model_validator

from repopilot.core.models import StrictModel, now

Scope = Literal["global", "project"]
Kind = Literal["user", "feedback", "project", "reference"]
Source = Literal["explicit_user", "verified_tool", "model_extracted"]
Status = Literal["candidate", "active", "superseded"]

# Defend against accidental storage of obvious credentials. This is a
# conservative heuristic, not a comprehensive data-loss-prevention system.
_CREDENTIAL = re.compile(
    r"(?i)(?:-----BEGIN (?:[A-Z ]*?)PRIVATE KEY-----|"
    r"\b(?:api[_ -]?key|secret|password|access[_ -]?token|authorization)\s*[:=]\s*\S+|"
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9_]{16,}))"
)


def check_memory_text(value: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError("Memory text cannot be empty.")
    if _CREDENTIAL.search(value):
        raise ValueError("Memory resembles a credential or private key; refusing to store it.")
    return value


def repository_id(root: Path) -> str:
    """Canonical OS path identity; never accept it from LLM arguments."""
    path = os.path.normcase(str(root.resolve()))
    return hashlib.sha256(path.encode("utf-8")).hexdigest()[:24]


def normalized_key(key: str) -> str:
    key = " ".join(key.strip().casefold().split())
    if not key or len(key) > 120:
        raise ValueError("Memory key must contain 1-120 characters.")
    return key


def automatic_key(content: str) -> str:
    """Opaque, stable deduplication key for simple /remember commands."""
    content = " ".join(content.casefold().split())
    return "note-" + hashlib.sha256(content.encode("utf-8")).hexdigest()[:20]


class MemoryMetadata(StrictModel):
    id: str = Field(default_factory=lambda: "mem_" + uuid4().hex)
    scope: Scope = "project"
    repo_id: str | None = None
    kind: Kind = "project"
    key: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1, max_length=240)
    source: Source = "explicit_user"
    source_session_id: str | None = None
    status: Status = "candidate"
    created_at: str = Field(default_factory=now)
    updated_at: str = Field(default_factory=now)

    @field_validator("key")
    @classmethod
    def validate_key(cls, value: str) -> str:
        return normalized_key(value)

    @field_validator("description")
    @classmethod
    def validate_text(cls, value: str) -> str:
        return check_memory_text(value)

    @model_validator(mode="after")
    def verify_scope(self) -> "MemoryMetadata":
        if self.scope == "project" and (not self.repo_id or not re.fullmatch(r"[0-9a-f]{24}", self.repo_id)):
            raise ValueError("Project memories require a canonical repository ID.")
        if self.scope == "global" and self.repo_id is not None:
            raise ValueError("Global memories must not have a repository ID.")
        return self


class MemoryRecord(MemoryMetadata):
    content: str = Field(min_length=1, max_length=2000)

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        return check_memory_text(value)
