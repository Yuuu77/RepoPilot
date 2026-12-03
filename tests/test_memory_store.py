"""S09 SQLite memory storage and per-repository isolation."""
from __future__ import annotations

import sqlite3

import pytest

from repopilot.memory.models import repository_id
from repopilot.memory.store import MemoryStore
from repopilot.storage.database import SessionStore


def _store(state_dir):
    session_store = SessionStore(state_dir)
    return session_store, MemoryStore(session_store.db)


def test_memory_persistence_across_sqlite_restarts(tmp_path):
    state = tmp_path / "state"
    repo_id = repository_id(tmp_path / "repo")
    connection, memory = _store(state)
    record = memory.add(scope="project", repo_id=repo_id, kind="project",
                        key="testing-framework", content="The project uses pytest.")
    assert record.id.startswith("mem_")
    assert record.status == "active"
    connection.close()

    reopened, again = _store(state)
    assert again.get_visible(record.id, repo_id).content == "The project uses pytest."
    reopened.close()


def test_scope_isolation_global_visibility_and_duplicate(tmp_path):
    connection, memory = _store(tmp_path / "state")
    a = repository_id(tmp_path / "repo_a")
    b = repository_id(tmp_path / "repo_b")
    own = memory.add(scope="project", repo_id=a, kind="project",
                     content="Only repo A uses Ruff.")
    global_note = memory.add(scope="global", repo_id=None, kind="user",
                             content="Prefer concise explanations.")
    assert own.id in {r.id for r in memory.visible(a)}
    assert own.id not in {r.id for r in memory.visible(b)}
    assert global_note.id in {r.id for r in memory.visible(a)}
    assert global_note.id in {r.id for r in memory.visible(b)}
    assert memory.get_visible(own.id, b) is None
    again = memory.add(scope="project", repo_id=a, kind="project",
                       content="Only repo A uses Ruff.")
    assert own.id == again.id
    assert len(memory.visible(a)) == 2
    connection.close()


def test_atomic_correction_candidate_review_and_forget_versions(tmp_path):
    connection, memory = _store(tmp_path / "state")
    rid = repository_id(tmp_path / "repo")
    first = memory.add(scope="project", repo_id=rid, kind="project", key="tests",
                       content="Use unittest.")
    candidate = memory.add(scope="project", repo_id=rid, kind="project", key="tests",
                           content="Use pytest.", source="model_extracted", status="candidate")
    assert memory.get_visible(first.id, rid, active_only=True) is not None
    assert memory.get_visible(candidate.id, rid, active_only=True) is None
    approved = memory.approve(candidate.id, rid)
    assert approved.content == "Use pytest."
    assert memory.get_visible(first.id, rid).status == "superseded"
    assert memory.by_ids([first.id, approved.id], rid) == [approved]
    assert memory.forget(first.id, rid) == 2
    assert memory.get_visible(candidate.id, rid) is None
    assert memory.visible(rid) == []
    connection.close()


def test_explicit_manual_correction_and_candidate_rejection(tmp_path):
    connection, memory = _store(tmp_path / "state")
    rid = repository_id(tmp_path / "repo")
    first = memory.add(scope="project", repo_id=rid, kind="project",
                       key="style", content="Indent with tabs.")
    revised = memory.add(scope="project", repo_id=rid, kind="project",
                         key="style", content="Indent with spaces.")
    assert revised.id != first.id
    assert [r.content for r in memory.visible(rid)] == ["Indent with spaces."]
    candidate = memory.add(scope="project", repo_id=rid, kind="feedback", key="tmp",
                           content="Prefer black formatting.", source="model_extracted",
                           status="candidate")
    memory.reject(candidate.id, rid)
    assert memory.get_visible(candidate.id, rid) is None
    assert memory.get_visible(revised.id, rid, active_only=True) is not None
    connection.close()


@pytest.mark.parametrize("secret", [
    "API_KEY=super-secret-123456789",
    "password: 123456abcdef",
    "-----BEGIN RSA PRIVATE KEY-----",
    "sk-test1234567890ABCDEFGHIJ",
])
def test_sensitive_content_is_rejected_without_database_change(tmp_path, secret):
    connection, memory = _store(tmp_path / "state")
    rid = repository_id(tmp_path / "repo")
    with pytest.raises(ValueError):
        memory.add(scope="project", repo_id=rid, kind="project", content=secret)
    assert memory.visible(rid) == []
    connection.close()


def test_invalid_scope_rejected_before_write(tmp_path):
    connection, memory = _store(tmp_path / "state")
    rid = repository_id(tmp_path / "repo")
    with pytest.raises(ValueError):
        memory.add(scope="project", repo_id=None, kind="project", content="X")
    with pytest.raises(ValueError):
        memory.add(scope="global", repo_id=rid, kind="user", content="X")
    count = connection.db.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    assert count == 0
    connection.close()


def test_manual_correction_clears_stale_candidate_and_auto_duplicate(tmp_path):
    connection, memory = _store(tmp_path / "state")
    rid = repository_id(tmp_path / "repo")
    manual = memory.add(scope="project", repo_id=rid, kind="project",
                        key="framework", content="pytest is required")
    repeated = memory.add(scope="project", repo_id=rid, kind="project",
                          key="framework", content="pytest is required",
                          source="model_extracted", status="candidate")
    assert repeated.id == manual.id and repeated.status == "active"
    candidate = memory.add(scope="project", repo_id=rid, kind="project",
                           key="framework", content="use unittest",
                           source="model_extracted", status="candidate")
    correction = memory.add(scope="project", repo_id=rid, kind="project",
                            key="framework", content="Use pytest for test cases")
    assert correction.status == "active"
    assert memory.get_visible(candidate.id, rid) is None
    assert len([r for r in memory.visible(rid)]) == 1
    connection.close()
