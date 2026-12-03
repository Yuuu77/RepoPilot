"""Regression checks: Git helper tools are hidden from model tool selection."""
from __future__ import annotations

import asyncio

import pytest

from repopilot.agents.roles import CODING_TOOLS, READ_TOOLS


@pytest.mark.parametrize("name", ["git_status", "git_diff"])
def test_git_helpers_not_exposed_or_callable_by_coding_agent(runtime_factory, name):
    runtime = runtime_factory()
    assert name not in READ_TOOLS
    assert name not in CODING_TOOLS

    # Implementation remains available for a future opt-in, without exposure to the LLM.
    assert name in runtime.registry.tools

    advertised = {item["function"]["name"]
                  for item in runtime.registry.definitions(CODING_TOOLS)}
    assert name not in advertised

    # Defense in depth: even if a model hallucinates a hidden tool call, reject it.
    result = asyncio.run(runtime.registry.execute(name, "{}", "Coding", CODING_TOOLS))
    assert not result.success
    assert "unavailable" in (result.error or "").lower()


def test_file_patch_tools_remain_exposed(runtime_factory):
    runtime = runtime_factory(edit_mode="direct")
    advertised = {item["function"]["name"]
                  for item in runtime.registry.definitions(CODING_TOOLS)}
    assert {"read_file", "write_file", "edit_file", "delete_file", "generate_patch"}.issubset(advertised)
