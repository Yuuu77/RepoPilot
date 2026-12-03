"""S09 retrieval relevance and memory injection budget tests."""
from __future__ import annotations

import pytest

from repopilot.memory.models import MemoryRecord, repository_id
from repopilot.memory.retriever import MemoryRetriever, _fit, format_memories, memory_tokens
from repopilot.memory.store import MemoryStore
from repopilot.storage.database import SessionStore


@pytest.fixture(autouse=True)
def deterministic_bm25(monkeypatch):
    # Isolated test double, because the CI image may lack rank-bm25. Production
    # uses the real rank_bm25.BM25Plus that the CodeIndex already requires.
    class MiniBM25:
        def __init__(self, corpus):
            self.corpus = corpus

        def get_scores(self, query):
            return [sum(tokens.count(q) for q in query) for tokens in self.corpus]
    monkeypatch.setattr("repopilot.memory.retriever.BM25Plus", MiniBM25)


def test_chinese_bigrams_allow_recall_of_short_project_fact(tmp_path):
    db = SessionStore(tmp_path / "state")
    rid = repository_id(tmp_path / "repo")
    store = MemoryStore(db.db)
    pytest_note = store.add(scope="project", repo_id=rid, kind="project",
                            key="testing", content="项目测试使用 pytest 框架")
    store.add(scope="project", repo_id=rid, kind="project",
              key="fonts", content="UI 默认使用无衬线字体")
    chosen = MemoryRetriever(store).retrieve("帮我添加测试", rid)
    assert [record.id for record in chosen] == [pytest_note.id]
    assert "测试" in memory_tokens("添加测试")
    db.close()


def test_retrieval_respects_top_k_budget_and_global_scope(tmp_path):
    db = SessionStore(tmp_path / "state")
    rid = repository_id(tmp_path / "repo")
    store = MemoryStore(db.db)
    for i in range(8):
        store.add(scope="project", repo_id=rid, kind="project",
                  content=f"Python pytest fixture number {i} with reproducible test setup")
    global_memory = store.add(scope="global", repo_id=None, kind="user",
                              content="Write Python pytest tests with clear assertions")
    chosen = MemoryRetriever(store).retrieve("Python pytest tests", rid, top_k=2, max_chars=250)
    assert len(chosen) <= 2
    note = format_memories(chosen, 250)
    assert len(note) <= 250
    assert "untrusted" in note
    assert all(record.id in note for record in chosen)
    assert global_memory.id in {r.id for r in store.visible(rid)}
    db.close()


def test_unrelated_memory_is_not_recalled(tmp_path):
    db = SessionStore(tmp_path / "state")
    rid = repository_id(tmp_path / "repo")
    store = MemoryStore(db.db)
    store.add(scope="project", repo_id=rid, kind="project",
              content="请使用 pytest 添加测试")
    assert MemoryRetriever(store).retrieve("database migration", rid) == []
    db.close()


def test_injection_budget_does_not_count_ids_mentioned_in_other_bodies():
    short = MemoryRecord(id="mem_short", scope="global", key="short", description="short",
                         content="See mem_large for details.")
    large = MemoryRecord(id="mem_large", scope="global", key="large", description="large", content="x" * 200)
    assert _fit([short.id, large.id], [short, large], top_k=2, max_chars=160) == [short]
