"""Hybrid Memory semantics without network or a real Chroma server.

A collection double exercises the same get/query/upsert/delete methods used by
MemoryVectorIndex; production Chroma integration is also tested when installed.
"""
from __future__ import annotations

import asyncio
import math

import pytest

from repopilot.memory.models import repository_id
from repopilot.memory.retriever import MemoryRetriever
from repopilot.memory.store import MemoryStore
from repopilot.memory.vector_index import MemoryVectorIndex
from repopilot.storage.database import SessionStore


class FakeCollection:
    def __init__(self):
        self.items = {}

    @staticmethod
    def matches(metadata, where):
        if "$or" in where:
            return any(FakeCollection.matches(metadata, term) for term in where["$or"])
        return all(metadata.get(key) == value for key, value in where.items())

    def get(self, *, where, include):
        pairs = [(key, row) for key, row in self.items.items()
                 if self.matches(row["metadata"], where)]
        return {"ids": [key for key, _ in pairs],
                "metadatas": [row["metadata"] for _, row in pairs]}

    def delete(self, *, ids):
        for memory_id in ids:
            self.items.pop(memory_id, None)

    def upsert(self, *, ids, embeddings, metadatas):
        for memory_id, vector, metadata in zip(ids, embeddings, metadatas):
            self.items[memory_id] = {"vector": vector, "metadata": metadata}

    def query(self, *, query_embeddings, where, n_results, include):
        target = query_embeddings[0]

        def cosine_distance(vector):
            dot = sum(a * b for a, b in zip(target, vector))
            norms = math.sqrt(sum(a * a for a in target) * sum(b * b for b in vector))
            return 1.0 - (dot / norms if norms else 0.0)

        ranked = sorted(((key, cosine_distance(row["vector"]))
                         for key, row in self.items.items()
                         if self.matches(row["metadata"], where)),
                        key=lambda p: (p[1], p[0]))[:n_results]
        return {"ids": [[key for key, _ in ranked]],
                "distances": [[distance for _, distance in ranked]]}


async def embed(texts):
    # A deterministic stand-in for semantic equivalence, not a real embedding
    # quality measurement. Semantic synonyms intentionally have no BM25 overlap.
    def vector(text):
        lower = text.casefold()
        if any(term in lower for term in ("pytest", "automated validation", "regression suite")):
            return [1.0, 0.0]
        if "chinese" in lower or "translate" in lower:
            return [0.0, 1.0]
        return [-1.0, 0.0]
    return [vector(text) for text in texts]


@pytest.fixture
def memories(tmp_path):
    db = SessionStore(tmp_path / "state")
    store = MemoryStore(db.db)
    rid = repository_id(tmp_path / "first")
    second = repository_id(tmp_path / "second")
    collection = FakeCollection()
    index = MemoryVectorIndex(tmp_path / "state", "embed-model-v1", embed,
                              collection_factory=lambda: collection)
    yield store, rid, second, collection, MemoryRetriever(store, index)
    db.close()


def run(coroutine):
    return asyncio.run(coroutine)


def test_dense_recovers_semantic_miss_and_hybrid_mode(memories):
    store, rid, _, collection, retriever = memories
    rule = store.add(scope="project", repo_id=rid, kind="project", key="testing-style",
                     content="All Python unit cases use pytest fixtures")
    unrelated = store.add(scope="project", repo_id=rid, kind="project",
                          content="Documentation should be written in Chinese")
    assert retriever.retrieve("automated validation", rid) == []
    chosen = run(retriever.retrieve_hybrid("automated validation", rid, strategy="hybrid"))
    assert [r.id for r in chosen] == [rule.id]
    assert retriever.last_mode == "hybrid"
    assert set(collection.items) == {rule.id, unrelated.id}
    assert all("content" not in item["metadata"] for item in collection.items.values())
    # Every result is a fresh SQLite MemoryRecord, not Chroma stored prose.
    assert chosen[0].content == rule.content


def test_filter_global_and_cross_repository_dense_scope(memories):
    store, rid, other_repo, collection, retriever = memories
    local = store.add(scope="project", repo_id=rid, kind="project",
                      content="pytest style in first repository")
    foreign = store.add(scope="project", repo_id=other_repo, kind="project",
                        content="pytest style in second repository")
    common = store.add(scope="global", repo_id=None, kind="user",
                       content="Always use pytest for automated checks")
    # Populate both scopes; the shared Chroma index may contain both repositories.
    run(retriever.retrieve_hybrid("automated validation", other_repo))
    first = run(retriever.retrieve_hybrid("automated validation", rid))
    assert foreign.id not in {r.id for r in first}
    assert {local.id, common.id}.issubset({r.id for r in first})
    assert set(collection.items) == {local.id, foreign.id, common.id}
    assert retriever.last_mode == "hybrid"


def test_candidate_not_indexed_approval_and_supersession(memories):
    store, rid, _, collection, retriever = memories
    pending = store.add(scope="project", repo_id=rid, kind="project", key="test-runner",
                        content="Use pytest for tests", source="model_extracted",
                        status="candidate")
    assert run(retriever.retrieve_hybrid("automated validation", rid)) == []
    assert pending.id not in collection.items
    store.approve(pending.id, rid)
    assert [r.id for r in run(retriever.retrieve_hybrid("automated validation", rid))] == [pending.id]
    assert pending.id in collection.items
    latest = store.add(scope="project", repo_id=rid, kind="project", key="test-runner",
                       content="Use pytest with regression fixtures")
    results = run(retriever.retrieve_hybrid("automated validation", rid))
    assert [r.id for r in results] == [latest.id]
    assert latest.id in collection.items and pending.id not in collection.items


def test_forget_prunes_vectors_and_never_resurrects(memories):
    store, rid, _, collection, retriever = memories
    record = store.add(scope="project", repo_id=rid, kind="project",
                       content="Use pytest for all tests")
    run(retriever.retrieve_hybrid("automated validation", rid))
    assert record.id in collection.items
    assert store.forget(record.id, rid) == 1
    assert run(retriever.retrieve_hybrid("automated validation", rid)) == []
    assert record.id not in collection.items


def test_reconcile_refresh_is_idempotent_and_skips_unchanged(memories):
    store, rid, _, collection, retriever = memories
    store.add(scope="project", repo_id=rid, kind="project",
              content="Use pytest for testing")
    assert run(retriever.sync_vectors(rid)) == {"indexed": 1, "removed": 0}
    assert run(retriever.sync_vectors(rid)) == {"indexed": 0, "removed": 0}


def test_dense_failure_is_bm25_fallback(memories):
    store, rid, _, collection, retriever = memories
    entry = store.add(scope="project", repo_id=rid, kind="project",
                      content="Use pytest for testing")

    async def broken(texts):
        raise RuntimeError("offline provider error (never expose details)")

    retriever.vector_index.embedder = broken
    chosen = run(retriever.retrieve_hybrid("pytest", rid, strategy="hybrid"))
    assert [r.id for r in chosen] == [entry.id]
    assert retriever.last_mode == "bm25"
    assert "RuntimeError" in retriever.last_degraded
    assert "offline provider error" not in retriever.last_degraded


def test_concurrent_worker_recall_shares_sync_and_keeps_query_metadata(memories):
    store, rid, _, _, retriever = memories

    async def recall():
        await retriever.retrieve_hybrid("earlier query", rid, strategy="dense")
        record = store.add(scope="project", repo_id=rid, kind="project",
                           content="Use pytest for testing")
        indexing_started = asyncio.Event()
        finish_indexing = asyncio.Event()
        both_queries_started = asyncio.Event()
        index_batches = []
        queries = []

        async def coordinated_embed(texts):
            if "\n" in texts[0]:
                index_batches.append(texts)
                indexing_started.set()
                await finish_indexing.wait()
            else:
                queries.append(texts[0])
                if len(queries) == 2:
                    both_queries_started.set()
                await both_queries_started.wait()
                if texts[0] == "pytest":
                    raise RuntimeError("test fallback")
            return await embed(texts)

        retriever.vector_index.embedder = coordinated_embed
        async with asyncio.timeout(5):
            async with asyncio.TaskGroup() as group:
                first = group.create_task(retriever.retrieve_with_metadata("automated validation", rid))
                await indexing_started.wait()
                second = group.create_task(retriever.retrieve_with_metadata("pytest", rid))
                await asyncio.sleep(0)
                finish_indexing.set()

        assert len(index_batches) == 1
        semantic, fallback = first.result(), second.result()
        assert [r.id for r in semantic.records] == [record.id]
        assert (semantic.mode, semantic.degraded, semantic.dense_hits) == ("hybrid", "", 1)
        assert [r.id for r in fallback.records] == [record.id]
        assert (fallback.mode, fallback.keyword_hits, fallback.dense_hits) == ("bm25", 1, 0)
        assert "RuntimeError" in fallback.degraded
        assert (retriever.last_mode, retriever.last_degraded) == ("dense", "")

    run(recall())


def test_chroma_failure_does_not_write_unapproved_or_wrong_scope(memories):
    store, rid, other_repo, collection, retriever = memories
    record = store.add(scope="project", repo_id=other_repo, kind="project",
                       content="Use pytest for tests")
    assert run(retriever.retrieve_hybrid("pytest", rid)) == []
    assert record.id not in collection.items


def test_memory_embedding_disabled_does_not_require_chroma(memories):
    store, rid, _, _, _ = memories
    record = store.add(scope="project", repo_id=rid, kind="project",
                       content="Always use pytest")
    fallback = MemoryRetriever(store)
    chosen = run(fallback.retrieve_hybrid("pytest", rid, strategy="hybrid"))
    assert [r.id for r in chosen] == [record.id]
    assert fallback.last_mode == "bm25"
    assert "not configured" in fallback.last_degraded


def test_real_chroma_persists_without_record_text(tmp_path):
    pytest.importorskip("chromadb")
    state = tmp_path / "state"
    db = SessionStore(state)
    rid = repository_id(tmp_path / "repo")
    store = MemoryStore(db.db)
    record = store.add(scope="project", repo_id=rid, kind="project",
                       content="pytest is the unit testing framework")
    first = MemoryVectorIndex(state, "fake-embedding-v1", embed)
    result = run(first.search("automated validation", store.visible(rid), rid))
    assert record.id in result
    second = MemoryVectorIndex(state, "fake-embedding-v1", embed)
    assert run(second.reconcile(store.visible(rid), rid)) == {"indexed": 0, "removed": 0}
    stored = second.collection().get(where=second.scope_filter(rid),
                                     include=["metadatas", "documents"])
    assert stored["ids"] == [record.id]
    assert not stored.get("documents") or stored["documents"] == [None]
    db.close()


def test_rrf_merges_keyword_and_semantic_candidates(memories):
    store, rid, _, _, retriever = memories
    lexical = store.add(scope="project", repo_id=rid, kind="project",
                        content="Lint checking enforces Python naming style")
    semantic = store.add(scope="project", repo_id=rid, kind="project",
                         content="pytest uses isolated fixture objects")
    result = run(retriever.retrieve_hybrid("lint automated validation", rid, top_k=2))
    assert {r.id for r in result} == {lexical.id, semantic.id}
    assert retriever.last_keyword_hits >= 1
    assert retriever.last_dense_hits >= 1
    assert retriever.last_mode == "hybrid"


def test_runtime_new_task_uses_dense_not_only_legacy_bm25(runtime_factory, tmp_path):
    from repopilot.core.models import ModelReply
    runtime = runtime_factory([ModelReply(text="ok")], legacy_memory=True)
    entry = runtime.memory_store.add(
        scope="project", repo_id=runtime.memory_repo_id, kind="project",
        content="Always use pytest for repository unit cases")
    assert runtime.memory_retriever.retrieve("automated validation", runtime.memory_repo_id) == []
    collection = FakeCollection()
    runtime.memory_retriever.vector_index = MemoryVectorIndex(
        tmp_path / "state", "stub-embedding", embed, collection_factory=lambda: collection)
    assert run(runtime.run("automated validation")).status == "completed"
    assert runtime.session.task.recalled_memory_ids == [entry.id]
    assert entry.id in str(runtime.provider.requests[0][0])
    assert any(ev["kind"] == "MemoryRecalled" and ev["data"]["mode"] == "hybrid"
               for ev in runtime.store.events(runtime.session.session_id))


def test_cli_write_approve_forget_reconcile_vectors(runtime_factory, tmp_path):
    from rich.console import Console
    from repopilot.cli.commands import dispatch
    from repopilot.cli.renderer import Renderer

    runtime = runtime_factory(legacy_memory=True)
    collection = FakeCollection()
    runtime.memory_retriever.vector_index = MemoryVectorIndex(
        tmp_path / "state", "stub-embedding", embed, collection_factory=lambda: collection)

    def command(value):
        run(dispatch(value, runtime, Renderer(Console(force_terminal=False, width=100))))

    command("/remember project test-runner | Use pytest for test cases")
    record = runtime.memory_store.visible(runtime.memory_repo_id)[0]
    assert record.id in collection.items
    command("/memory search automated validation")
    command("/memory forget " + record.id)
    assert record.id not in collection.items
    assert runtime.memory_store.visible(runtime.memory_repo_id) == []
