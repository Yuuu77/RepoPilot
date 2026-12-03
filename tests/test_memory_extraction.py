"""Ensure model proposals do not become high-trust long-term memory."""
from __future__ import annotations

import json

import pytest

from repopilot.memory.extractor import MemoryExtractor, ProposedMemory, parse_candidates
from repopilot.memory.store import MemoryStore
from repopilot.storage.database import SessionStore


def test_parser_enforces_structure_and_number():
    record = {"key":"unit-tests", "kind":"project", "persistence":"persistent",
              "description":"Test style", "content":"Use pytest."}
    assert len(parse_candidates("```json\n" + json.dumps([record]) + "\n```")) == 1
    with pytest.raises(ValueError):
        parse_candidates(json.dumps([record] * 4))
    with pytest.raises(ValueError):
        parse_candidates(json.dumps([{**record, "extra":"x"}]))
    with pytest.raises(ValueError):
        parse_candidates("not-json")


def test_temporaries_secrets_and_current_task_are_excluded(tmp_path):
    connection = SessionStore(tmp_path / "state")
    extractor = MemoryExtractor(MemoryStore(connection.db))
    def candidate(content, *, persistence="persistent"):
        return ProposedMemory(key="key", kind="project", description="General rule",
                              content=content, persistence=persistence)
    assert extractor.valid(candidate("Use pytest in future tasks."))
    assert not extractor.valid(candidate("这次不要运行测试"))
    assert not extractor.valid(candidate("Do not create files in this session."))
    assert not extractor.valid(candidate("Use pytest", persistence="current_task"))
    assert not extractor.valid(candidate("API_KEY=secret_abc"))
    connection.close()
