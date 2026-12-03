"""Markdown memory persistence, migration, and version selection."""
from __future__ import annotations

import pytest

from repopilot.memory.markdown_store import MarkdownMemoryStore
from repopilot.memory.models import repository_id
from repopilot.memory.store import MemoryStore
from repopilot.storage.database import SessionStore


def test_markdown_catalog_and_lifecycle(tmp_path):
    directory = tmp_path / "memory"
    repo = repository_id(tmp_path / "repo")
    other = repository_id(tmp_path / "other")
    store = MarkdownMemoryStore(None, directory)
    active = store.add(scope="project", repo_id=repo, kind="project", key="test tooling",
                       description="Project testing framework", content="Write tests with pytest.")
    candidate = store.add(scope="project", repo_id=repo, kind="feedback", key="test tooling",
                          content="Write tests with unittest.", status="candidate")
    global_note = store.add(scope="global", repo_id=None, kind="user",
                            content="Prefer small patches.")
    catalog = {entry.id: entry for entry in store.catalog(repo)}
    assert set(catalog) == {active.id, global_note.id}
    assert {entry.id for entry in store.catalog(other)} == {global_note.id}
    assert "content" not in catalog[active.id].model_dump()
    index = store.index_path.read_text(encoding="utf-8")
    assert f"{active.id}.md" in index
    assert candidate.id not in index
    assert "Write tests with pytest." not in index

    approved = store.approve(candidate.id, repo)
    assert store.by_ids([active.id, approved.id], repo) == [approved]
    assert store.get_visible(active.id, repo).status == "superseded"
    assert (directory / f"{approved.id}.md").read_text(encoding="utf-8").endswith(
        "Write tests with unittest.\n"
    )
    reopened = MarkdownMemoryStore(None, directory)
    assert reopened.get_visible(approved.id, repo) == approved
    assert reopened.forget(active.id, repo) == 2
    assert reopened.by_ids([active.id, approved.id, global_note.id], repo) == [global_note]


def test_edited_markdown_version_cannot_reuse_stale_selection(tmp_path):
    directory = tmp_path / "memory"
    store = MarkdownMemoryStore(None, directory)
    record = store.add(scope="global", repo_id=None, kind="feedback",
                       description="Test assertion style", content="Use assertTrue.")
    old = store.catalog("")[0]
    path = directory / f"{record.id}.md"
    path.write_text(path.read_text(encoding="utf-8").replace(
        "Use assertTrue.", "Use self.assertEqual instead."
    ), encoding="utf-8")
    assert store.by_ids([record.id], "", revisions={record.id: old.revision}) == []
    current = store.catalog("")[0]
    selected = store.by_ids([record.id], "", revisions={record.id: current.revision})
    assert selected[0].content == "Use self.assertEqual instead."


def test_markdown_recovery_rolls_back_multi_file_update(tmp_path, monkeypatch):
    directory = tmp_path / "memory"
    store = MarkdownMemoryStore(None, directory)
    original = store.add(scope="global", repo_id=None, kind="user", key="style",
                         content="Use tabs.")
    write = store._write
    failed = False

    def fail_index_once(filename, content):
        nonlocal failed
        if filename == "MEMORY.md" and not failed:
            failed = True
            raise OSError("simulated temporary disk failure")
        return write(filename, content)

    monkeypatch.setattr(store, "_write", fail_index_once)
    with pytest.raises(OSError, match="simulated"):
        store.add(scope="global", repo_id=None, kind="user", key="style", content="Use spaces.")
    reopened = MarkdownMemoryStore(None, directory)
    assert reopened.visible("") == [original]
    assert {path.name for path in directory.glob("*.md")} == {"MEMORY.md", f"{original.id}.md"}


def test_markdown_migration_keeps_ids_and_is_not_repeated(tmp_path):
    connection = SessionStore(tmp_path / "state")
    legacy = MemoryStore(connection.db)
    existing = legacy.add(scope="global", repo_id=None, kind="user", key="workflow",
                          content="Run lint before tests.")
    unrelated = legacy.add(scope="global", repo_id=None, kind="user", key="locale",
                           content="Write in Chinese.")
    directory = tmp_path / "memory"
    memory = MarkdownMemoryStore(connection.db, directory)
    assert set(record.id for record in memory.visible("")) == {existing.id, unrelated.id}
    assert legacy.get_visible(existing.id, "") == existing

    assert memory.forget(existing.id, "") == 1
    assert legacy.get_visible(existing.id, "") is None
    assert legacy.get_visible(unrelated.id, "") == unrelated
    legacy.add(scope="global", repo_id=None, kind="user", key="workflow",
               content="Run lint after tests.")
    reopened = MarkdownMemoryStore(connection.db, directory)
    assert reopened.visible("") == [unrelated]
    connection.close()

