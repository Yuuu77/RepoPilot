from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import BaseModel, Field, SecretStr


class Settings(BaseModel):
    api_key: SecretStr = SecretStr("")
    base_url: str = "https://api.openai.com/v1"
    model: str = ""
    stream: bool = True
    model_timeout_seconds: float = Field(default=60, gt=0, allow_inf_nan=False)
    embedding_model: str = ""
    bash_path: str = ""
    state_dir: Path = Field(default_factory=lambda: Path.home() / ".repopilot")
    max_model_calls: int = Field(default=24, ge=1, le=200)
    max_tool_calls: int = Field(default=60, ge=1, le=1000)
    max_retries: int = Field(default=2, ge=0, le=10)
    max_seconds: float = Field(default=300, gt=0, le=3600)
    max_output_chars: int = Field(default=120000, ge=1000, le=1000000)
    worker_enabled: bool = True
    worker_max_concurrency: int = Field(default=3, ge=1, le=8)
    worker_max_turns: int = Field(default=20, ge=1, le=30)
    worker_timeout_seconds: float = Field(default=90, gt=0, le=600)
    worker_max_result_chars: int = Field(default=6000, ge=200, le=16000)
    context_chars: int = Field(default=60000, ge=4000)
    context_soft_limit: int = Field(default=48000, ge=2000)
    tool_result_preview_chars: int = Field(default=4000, ge=100, le=16000)
    keep_recent_tool_results: int = Field(default=3, ge=0, le=50)
    context_llm_summary: bool = True
    context_summary_max_chars: int = Field(default=4000, ge=500, le=16000)
    # S09 Memory: optional recall, explicit writes, and review-only extraction.
    memory_enabled: bool = True
    memory_auto_extract: bool = False
    memory_top_k: int = Field(default=4, ge=1, le=10)
    memory_selector_model: str = ""
    memory_selector_timeout_seconds: float = Field(default=8.0, gt=0, le=60)
    memory_selector_enable_thinking: bool | None = None
    # Historical benchmarks accept the previous memory retrieval settings.
    memory_retrieval_strategy: Literal["bm25", "dense", "hybrid"] = "hybrid"
    # Empty = reuse REPOPILOT_EMBEDDING_MODEL; when both are empty use BM25.
    memory_embedding_model: str = ""
    # Cosine distance cap helps avoid unrelated memories in a small collection.
    memory_dense_max_distance: float = Field(default=0.65, ge=0, le=2)
    memory_max_chars: int = Field(default=2000, ge=200, le=10000)
    memory_support_enabled: bool = False
    memory_support_model: str = ""
    memory_support_timeout_seconds: float = Field(default=8.0, gt=0, le=60)
    memory_extract_timeout_seconds: float = Field(default=30.0, gt=0, le=180)
    # Write-time cross-key consolidation; new confirmed facts win conflicts.
    memory_consolidation_enabled: bool = True
    memory_consolidation_timeout_seconds: float = Field(default=25.0, gt=0, le=120)
    # direct: y/n writes to worktree immediately; verified: legacy test-copy workflow.
    edit_mode: Literal["direct", "verified"] = "direct"
    checkpoint_retention_days: int = Field(default=7, ge=1, le=365)
    checkpoint_max_per_session: int = Field(default=20, ge=1, le=1000)
    checkpoint_max_size_mb: int = Field(default=500, ge=1, le=10000)

    @classmethod
    def load(cls, directory: Path | None = None) -> Settings:
        # Never crawl a repository for credentials or overwrite the environment.
        values = dict(dotenv_values((directory or Path.cwd()) / ".env"))
        values.update(os.environ)
        data = {}
        for key in cls.model_fields:
            value = values.get(f"REPOPILOT_{key.upper()}")
            if value in (None, "") and key in {
                "worker_enabled", "worker_max_turns", "worker_timeout_seconds",
                "worker_max_result_chars",
            }:
                legacy_key = key.removeprefix("worker_").upper()
                value = values.get(f"REPOPILOT_SUBAGENT_{legacy_key}")
            if value not in (None, ""):
                data[key] = value
        return cls(**data)

    def require_model(self) -> None:
        if not self.model or not self.api_key.get_secret_value():
            raise ValueError("Configure REPOPILOT_MODEL and REPOPILOT_API_KEY in .env.")
