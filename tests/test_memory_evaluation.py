"""Memory Eval: exact metrics, isolated fixtures, failure accounting, and Agent wiring.

All mock semantic/LLM assertions below check the EVALUATION HARNESS ONLY.
They must not be presented as real Dense retrieval or live LLM performance.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from repopilot.config import Settings
from repopilot.core.models import ModelReply
from repopilot.evaluation.memory_metrics import (classification_scores, percentile,
                                                   retrieval_scores, summarize_agent,
                                                   summarize_retrieval)
from repopilot.evaluation.memory_runner import (AgentCase, CorpusEntry, ConsolidationCase,
                                                  RetrievalCase, evaluate_agent_cases,
                                                  evaluate_consolidation_cases,
                                                  load_list, run_memory_eval, validate_gold)
from repopilot.memory.models import repository_id
from repopilot.memory.store import MemoryStore
from repopilot.storage.database import SessionStore
from test_memory_hybrid import FakeCollection
from conftest import ScriptedProvider

ROOT = Path(__file__).parents[1] / "examples"


def run(coro):
    return asyncio.run(coro)


def test_retrieval_scores_two_gold_and_unanswerable():
    s = retrieval_scores(["noise", "A", "noise", "B"], {"A", "B"}, k=4)
    assert s["recall_at_k"] == 1
    assert s["precision_at_k"] == .5
    assert s["mrr_at_k"] == .5
    assert s["hit_at_k"] == 1
    assert 0 < s["ndcg_at_k"] < 1
    miss = retrieval_scores(["noise"], {"A"}, k=4)
    assert miss["recall_at_k"] == miss["mrr_at_k"] == 0
    empty = retrieval_scores([], set(), k=4)
    assert empty["recall_at_k"] is None and empty["false_recall"] == 0
    assert retrieval_scores(["noise"], set(), k=4)["false_recall"] == 1
    with pytest.raises(ValueError):
        retrieval_scores([], set(), k=0)


def test_summary_excludes_degraded_and_negatives():
    base = {"strategy": "bm25", "available": True, "gold_ids": ["A"],
            "metrics": retrieval_scores(["A"], {"A"}, k=4),
            "latency_ms": 10.0, "degraded": "", "scope_leakage_count": 0,
            "stale_recall_count": 0}
    negative = {**base, "gold_ids": [], "metrics": retrieval_scores(["Z"], set(), k=4)}
    degraded = {**base, "strategy": "dense", "available": False, "degraded": "API down", "metrics": None}
    summary = summarize_retrieval([base, negative, degraded], k=4)
    assert summary["bm25"]["recall_at_4"] == 1
    assert summary["bm25"]["false_recall_rate"] == 1
    assert summary["dense"]["recall_at_4"] is None
    assert summary["dense"]["unavailable_queries"] == 1
    assert percentile([1, 3], 95) == pytest.approx(2.9)


def test_labeled_fixture_sizes_and_gold_consistency():
    memories = load_list(ROOT / "memory_eval_corpus.json", "memories", CorpusEntry)
    queries = load_list(ROOT / "memory_eval_queries.json", "queries", RetrievalCase)
    tasks = load_list(ROOT / "memory_eval_agent_tasks.json", "tasks", AgentCase)
    cases = load_list(ROOT / "memory_eval_consolidation_cases.json", "cases", ConsolidationCase)
    assert len(memories) >= 40 and sum(m.status == "active" for m in memories) >= 40
    assert len(queries) == 50 and len(tasks) == 18 and len(cases) == 25
    assert {q.category for q in queries} == {"keyword", "semantic", "multi_memory", "negative", "scope_stale"}
    assert {c.expected_relation for c in cases} == {"duplicate", "update", "conflict", "related", "unrelated"}
    validate_gold(memories, queries, tasks)
    with pytest.raises(ValueError, match="Unknown memory alias"):
        validate_gold(memories, [queries[0].model_copy(update={"gold_aliases": ["unknown"]})], [])


def test_bm25_only_full_suite_isolated_and_marks_dense_unavailable(tmp_path, monkeypatch):
    # This test uses the repository's dependency stub; production CLI uses real BM25Plus.
    settings = Settings(state_dir=tmp_path / "USER_STATE", memory_enabled=True)
    output = tmp_path / "isolated"
    report = run(run_memory_eval(corpus_path=ROOT / "memory_eval_corpus.json",
        queries_path=ROOT / "memory_eval_queries.json", output=output,
        settings=settings, k=4))
    assert report["dataset"]["query_count"] == 50
    assert report["retrieval_summary"]["bm25"]["available_queries"] == 50
    assert report["retrieval_summary"]["dense"]["available_queries"] == 0
    assert report["retrieval_summary"]["hybrid"]["mrr_at_4"] is None
    assert report["retrieval_summary"]["bm25"]["scope_leakage_count"] == 0
    assert report["retrieval_summary"]["bm25"]["stale_recall_count"] == 0
    assert not settings.state_dir.exists(), "Eval may not write to user settings.state_dir"
    assert (output / "report.json").exists() and (output / "records.json").exists()
    assert (output / "report.md").exists() and (output / "manifest.json").exists()
    details = json.loads((output / "records.json").read_text(encoding="utf-8"))
    assert len(details) == 150
    assert {r["strategy"] for r in details} == {"bm25", "dense", "hybrid"}
    assert all(not r["available"] and r["metrics"] is None
               for r in details if r["strategy"] in {"dense", "hybrid"})
    store = SessionStore(output / "state")
    try:
        db = MemoryStore(store.db)
        ids = json.loads((output / "manifest.json").read_text(encoding="utf-8"))["alias_to_memory_id"]
        repo = repository_id(output / "fixture_repo")
        assert db.get_visible(ids["old_test"], repo).status == "superseded"
        assert db.get_visible(ids["candidate_test"], repo).status == "candidate"
        assert not db.get_visible(ids["f01"], repo)
        assert ids["f01"] not in {m.id for m in db.visible(repo)}
    finally:
        store.close()
    with pytest.raises(FileExistsError):
        run(run_memory_eval(corpus_path=ROOT / "memory_eval_corpus.json",
            queries_path=ROOT / "memory_eval_queries.json", output=output,
            settings=settings))


class MockSemanticService:
    """A synthetic test-only embedding service. Never used by CLI benchmarks."""
    def __init__(self, config):
        self.model = "mock-test-model"
        self.client = object()
        self.reason = ""
        self.closed = False

    async def embed(self, texts):
        vectors = []
        for value in texts:
            v = value.casefold()
            if any(t in v for t in ("pytest", "质量验证", "自动化质量验证")):
                vectors.append([1.0, 0.0, 0.0])
            elif "redis" in v:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return vectors

    async def close(self):
        self.closed = True


def test_hybrid_runner_calls_real_retriever_with_synthetic_vector_double(tmp_path, monkeypatch):
    collections = {}
    monkeypatch.setattr("repopilot.memory.vector_index.MemoryVectorIndex.collection",
        lambda self: collections.setdefault(str(self.directory), FakeCollection()))
    output = tmp_path / "mock-index"
    report = run(run_memory_eval(corpus_path=ROOT / "memory_eval_corpus.json",
        queries_path=ROOT / "memory_eval_queries.json", output=output,
        settings=Settings(), embedding_service_factory=MockSemanticService))
    assert report["retrieval_summary"]["bm25"]["available_queries"] == 50
    assert report["retrieval_summary"]["dense"]["available_queries"] == 50
    assert report["retrieval_summary"]["hybrid"]["available_queries"] == 50
    rows = json.loads((output / "records.json").read_text(encoding="utf-8"))
    selected = [r for r in rows if r["query_id"] == "q011"]
    assert len(selected) == 3
    assert any(r["strategy"] == "dense" and "testing-framework" in r["retrieved_keys"] for r in selected)
    assert all(r["scope_leakage_count"] == 0 for r in rows if r["available"])
    assert all(r["stale_recall_count"] == 0 for r in rows if r["available"])
    assert "N/A" not in (output / "report.md").read_text(encoding="utf-8").split("| hybrid |")[1].split("\n")[0]


def test_large_eval_corpus_respects_embedding_provider_batch_limit(tmp_path, monkeypatch):
    """Regression: production index batches must stay below provider limits.

    Qwen3.7 embedding supports <=20 texts per request. The original 32-text
    upsert batch passed single-memory CLI tests but broke the 56-memory eval.
    """
    collections = {}
    monkeypatch.setattr("repopilot.memory.vector_index.MemoryVectorIndex.collection",
        lambda self: collections.setdefault(str(self.directory), FakeCollection()))

    seen_batch_sizes = []

    class BatchLimitedService(MockSemanticService):
        async def embed(self, texts):
            seen_batch_sizes.append(len(texts))
            if len(texts) > 20:
                raise ValueError("provider batch limit exceeded")
            return await super().embed(texts)

    report = run(run_memory_eval(corpus_path=ROOT / "memory_eval_corpus.json",
        queries_path=ROOT / "memory_eval_queries.json", output=tmp_path / "batch-limited",
        settings=Settings(), embedding_service_factory=BatchLimitedService))
    assert seen_batch_sizes and max(seen_batch_sizes) <= 20
    assert report["retrieval_summary"]["dense"]["available_queries"] == 50
    assert report["retrieval_summary"]["hybrid"]["available_queries"] == 50


def test_scripted_agent_eval_runs_real_runtime_in_new_sessions(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    state = tmp_path / "state"
    conn = SessionStore(state)
    memory = MemoryStore(conn.db)
    old = memory.add(scope="project", repo_id=repository_id(repo), kind="project",
                     key="test_framework", content="项目测试框架必须使用 pytest。")
    conn.close()
    case = AgentCase(task_id="a01", prompt="只根据记忆回答项目要求的测试框架，不要调用工具。",
                     required_phrases=["pytest"], gold_aliases=["p01"])
    def scripted(_case, mode):
        async def respond(messages, tools, callback):
            has_memory = any(old.id in str(m.get("content", "")) for m in messages)
            return ModelReply(text="pytest" if has_memory else "无法确认", tokens=9)
        return ScriptedProvider([respond])
    records = run(evaluate_agent_cases(repo, Settings(state_dir=state, model="test-model"),
        [case], {"p01": old.id}, "embedding not configured", provider_factory=scripted))
    assert len(records) == 4
    assert next(x for x in records if x["strategy"] == "none")["success"] is False
    assert next(x for x in records if x["strategy"] == "bm25")["success"] is True
    assert not next(x for x in records if x["strategy"] == "dense")["available"]
    assert summarize_agent(records)["bm25"]["task_success_rate"] == 1.0
    assert len({x["session_id"] for x in records if x.get("session_id")}) == 2


def test_scripted_consolidation_eval_real_sql_mutations(tmp_path):
    cases = [ConsolidationCase(case_id="case01", old_key="old-test-framework",
            old_content="tests use unittest", new_key="new-test-framework",
            new_content="tests use pytest", expected_relation="conflict"),
            ConsolidationCase(case_id="case02", old_key="old-test-directory",
            old_content="tests run in old directory", new_key="new-test-directory",
            new_content="tests must use fixtures", expected_relation="related")]
    def scripted(case):
        async def respond(messages, tools, callback):
            payload = json.loads(messages[1]["content"].split("[MEMORY DATA]\n", 1)[1])
            return ModelReply(text=json.dumps({"relations": [
                {"memory_id": obj["memory_id"], "relation": case.expected_relation}
                for obj in payload["old_memories"]]}))
        return ScriptedProvider([respond])
    output = tmp_path / "output"
    output.mkdir()
    rows = run(evaluate_consolidation_cases(cases, output,
        Settings(memory_retrieval_strategy="bm25"), MockSemanticService(Settings()),
        provider_factory=scripted))
    assert all(r["available"] for r in rows)
    assert rows[0]["superseded_old"] is True
    assert rows[0]["stale_recall_count"] == 0
    assert rows[1]["superseded_old"] is False
    score = classification_scores(rows)
    assert score["conflict_f1"] == 1.0 and score["false_supersede_rate"] == 0.0


def test_consolidation_false_supersede_is_counted():
    record = {"available": True, "expected_relation": "related",
        "predicted_relation": "conflict", "superseded_old": True,
        "stale_recall_count": 0, "latency_ms": 20}
    stats = classification_scores([record])
    assert stats["false_supersede_rate"] == 1.0
    assert stats["conflict_precision"] == 0.0
