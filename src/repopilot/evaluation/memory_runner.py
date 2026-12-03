"""Isolated, reproducible Memory RAG / Agent / Consolidation evaluation.

Corpus and query fixtures are seeded into a NEW evaluation-owned SQLite file.
Never reads or mutates a user's existing RepoPilot state. Real Dense retrieval
uses the same MemoryVectorIndex/MemoryRetriever as the production Agent.
"""
from __future__ import annotations

import asyncio
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import Field, model_validator

from repopilot.config import Settings
from repopilot.core.models import StrictModel
from repopilot.evaluation.memory_metrics import (classification_scores, retrieval_scores,
                                                   retrieval_failure_cases, summarize_agent,
                                                   summarize_retrieval, summarize_retrieval_categories)
from repopilot.memory.models import repository_id
from repopilot.memory.retriever import MemoryRetriever
from repopilot.memory.store import MemoryStore
from repopilot.memory.vector_index import MemoryVectorIndex
from repopilot.storage.database import SessionStore


class CorpusEntry(StrictModel):
    alias: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,50}$")
    scope: str = Field(pattern=r"^(global|project)$")
    repo: str = Field(pattern=r"^(primary|foreign)$")
    kind: str = Field(pattern=r"^(user|feedback|project|reference)$")
    key: str = Field(min_length=1, max_length=120)
    content: str = Field(min_length=1, max_length=2000)
    status: str = Field(pattern=r"^(active|candidate|superseded)$")

    @model_validator(mode="after")
    def check_scope(self):
        if self.scope == "global" and self.repo != "primary":
            raise ValueError("Global fixture records must use repo=primary.")
        return self


class RetrievalCase(StrictModel):
    query_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,50}$")
    category: str = Field(pattern=r"^(keyword|semantic|multi_memory|negative|scope_stale)$")
    query: str = Field(min_length=1, max_length=2000)
    repo: str = Field(default="primary", pattern=r"^(primary|foreign)$")
    gold_aliases: list[str]
    forbidden_aliases: list[str] = Field(default_factory=list)


class AgentCase(StrictModel):
    task_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,50}$")
    prompt: str = Field(min_length=1, max_length=2000)
    required_phrases: list[str] = Field(min_length=1)
    forbidden_phrases: list[str] = Field(default_factory=list)
    gold_aliases: list[str] = Field(min_length=1)
    require_zero_tools: bool = True


class ConsolidationCase(StrictModel):
    case_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,50}$")
    old_key: str
    old_content: str
    new_key: str
    new_content: str
    expected_relation: str = Field(pattern=r"^(duplicate|update|conflict|related|unrelated)$")


def load_list(path: Path, container: str, schema: type) -> list:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != 1 or not isinstance(data.get(container), list):
        raise ValueError(f"Invalid Memory Eval dataset: {path.name}.")
    rows = [schema.model_validate(row) for row in data[container]]
    key = {"memories": "alias", "queries": "query_id", "tasks": "task_id", "cases": "case_id"}[container]
    ids = [getattr(row, key) for row in rows]
    if len(ids) != len(set(ids)) or len(rows) > 500:
        raise ValueError(f"Duplicate identifiers or oversized dataset in {path.name}.")
    return rows


def validate_gold(memories: list[CorpusEntry], cases: list[RetrievalCase],
                  agent_tasks: list[AgentCase]) -> None:
    by_alias = {m.alias: m for m in memories}
    for item in [*cases, *agent_tasks]:
        aliases = [*item.gold_aliases]
        if isinstance(item, RetrievalCase):
            aliases += item.forbidden_aliases
            if set(item.gold_aliases) & set(item.forbidden_aliases):
                raise ValueError("Gold and forbidden memory aliases overlap.")
        if any(alias not in by_alias for alias in aliases):
            raise ValueError(f"Unknown memory alias referenced by {item!r}.")
        for alias in item.gold_aliases:
            memory = by_alias[alias]
            if memory.status != "active":
                raise ValueError(f"Gold memory {alias} must be active.")
            if isinstance(item, RetrievalCase) and memory.scope == "project" and memory.repo != item.repo:
                raise ValueError(f"Gold memory {alias} belongs to another repository.")
    active_keys = [(m.scope, m.repo if m.scope == "project" else "global", m.key)
                   for m in memories if m.status == "active"]
    if len(set(active_keys)) != len(active_keys):
        raise ValueError("Fixture contains multiple active memories with the same scope/key.")


def seed_memories(store: MemoryStore, entries: list[CorpusEntry], repo_ids: dict[str, str]) -> dict[str, str]:
    """Use real MemoryStore CRUD; create superseded versions BEFORE active ones."""
    alias_to_id: dict[str, str] = {}
    ordered = sorted(entries, key=lambda m: 0 if m.status == "superseded" else 1 if m.status == "active" else 2)
    for item in ordered:
        entry = store.add(scope=item.scope,
                          repo_id=repo_ids[item.repo] if item.scope == "project" else None,
                          kind=item.kind, key=item.key, content=item.content,
                          source="model_extracted" if item.status == "candidate" else "explicit_user",
                          status="candidate" if item.status == "candidate" else "active")
        alias_to_id[item.alias] = entry.id
    for item in entries:
        visible = store.get_visible(alias_to_id[item.alias], repo_ids[item.repo])
        if not visible or visible.status != item.status:
            raise ValueError(f"Fixture {item.alias} was not seeded with status={item.status}.")
    return alias_to_id


class EmbeddingService:
    """Real provider-only embeddings with transparent batching and request cache."""
    def __init__(self, settings: Settings):
        self.model = settings.memory_embedding_model or settings.embedding_model
        self.client: Any = None
        self.reason = ""
        self.cached: dict[str, list[float]] = {}
        if not self.model:
            self.reason = "Embedding model not configured. Dense and Hybrid skipped."
        elif not settings.api_key.get_secret_value():
            self.reason = "API key not configured. Dense and Hybrid skipped."
        else:
            try:
                from openai import AsyncOpenAI
                self.client = AsyncOpenAI(api_key=settings.api_key.get_secret_value(),
                                          base_url=settings.base_url, max_retries=0, timeout=60)
            except (ImportError, RuntimeError, ValueError) as error:
                self.reason = f"Embedding client unavailable ({type(error).__name__})."

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if self.client is None:
            raise RuntimeError("Embedding client unavailable")
        unknown = list(dict.fromkeys(t for t in texts if t not in self.cached))
        if unknown:
            reply = await self.client.embeddings.create(model=self.model, input=unknown)
            indexed = {int(item.index): list(item.embedding) for item in reply.data}
            if set(indexed) != set(range(len(unknown))) or any(not v for v in indexed.values()):
                raise ValueError("Invalid embedding response; incomplete indices.")
            self.cached.update({t: indexed[i] for i, t in enumerate(unknown)})
        return [self.cached[t] for t in texts]

    async def close(self) -> None:
        if self.client is not None:
            await self.client.close()


def write_json(file: Path, data: dict | list) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _rounded(value: Any) -> str:
    return "N/A" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)


def render_markdown(report: dict[str, Any]) -> str:
    k = report["k"]
    out = ["# RepoPilot Memory Eval", "",
           "This report uses a fixed, labeled, isolated corpus. Unavailable strategies are **not** graded.", "",
           f"Retrieval queries: {report['dataset']['query_count']} | Memory records: {report['dataset']['memory_count']} | Top-K: {k}",
           "", "## Retrieval", "",
           f"| Strategy | Available / Total | Recall@{k} | MRR@{k} | Hit@{k} | Precision@{k} | False Recall | P95 ms | Scope leaks | Stale hits |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, s in report["retrieval_summary"].items():
        out.append("| " + " | ".join([name, f"{s['available_queries']}/{s['queries']}",
            _rounded(s[f"recall_at_{k}"]), _rounded(s[f"mrr_at_{k}"]),
            _rounded(s[f"hit_at_{k}"]), _rounded(s[f"precision_at_{k}"]),
            _rounded(s["false_recall_rate"]), _rounded(s["latency_p95_ms"]),
            str(s["scope_leakage_count"]), str(s["stale_recall_count"])]) + " |")
    out += ["", "## By query category", "",
            f"| Category | Strategy | Valid | Recall@{k} | Hit@{k} | False Recall |",
            "|---|---|---:|---:|---:|---:|"]
    for category, strategies in report["retrieval_by_category"].items():
        for name, s in strategies.items():
            out.append("| " + " | ".join([category, name,
                f"{s['available']}/{s['queries']}", _rounded(s[f"recall_at_{k}"]),
                _rounded(s[f"hit_at_{k}"]), _rounded(s["false_recall_rate"])]) + " |")
    out += ["", "## Failure analysis", "",
        f"Total inspectable failures: {report['failure_count']} (first 40 written to `failures.json`).", ""]
    out += ["", "## Agent (optional live LLM)", ""]
    if "agent_summary" in report:
        out += ["| Memory | Available / Total | Task Success | Memory Hit | Mean Tokens | P95 ms |",
                "|---|---:|---:|---:|---:|---:|"]
        for name, s in report["agent_summary"].items():
            out.append("| " + " | ".join([name, f"{s['available_tasks']}/{s['tasks']}",
                        _rounded(s["task_success_rate"]), _rounded(s["memory_recall_hit_rate"]),
                        _rounded(s["mean_tokens"]), _rounded(s["latency_p95_ms"])]) + " |")
    else:
        out += ["Not run. Add `--with-agent` to opt in to live chat-model API calls."]
    out += ["", "## Consolidation (optional live LLM)", ""]
    if "consolidation_summary" in report:
        s = report["consolidation_summary"]
        out.append("Cases: {}/{} | Relation accuracy: {} | Conflict F1: {} | False Supersede: {}".format(
            s["evaluated_cases"], s["cases"], _rounded(s["relation_accuracy"]),
            _rounded(s["conflict_f1"]), _rounded(s["false_supersede_rate"])))
    else:
        out += ["Not run. Add `--with-consolidation` to opt in to live LLM classification."]
    out += ["", "## Interpretation", "",
            "- `N/A` means unmeasured, not 0. Dense/Hybrid must use a configured working embedding API.",
            "- Precision@K uses a fixed K denominator; scores use exact memory IDs, not LLM judgment.",
            "- Queries with no gold memories are scored via False Recall, separately from positive queries.",
            "- Agent Task Success is an exact required/forbidden phrase heuristic, not verified code repair.",
            "- This fixture is a synthetic benchmark, not a claim about real-world model performance.",
            "- Raw query results and failure reasons are in `records.json`; agent/consolidation details have their own JSON files.", ""]
    return "\n".join(out)


async def evaluate_retrieval_cases(store: MemoryStore, index: MemoryVectorIndex | None,
                                   cases: list[RetrievalCase], ids: dict[str, str],
                                   repo_ids: dict[str, str], *, k: int, max_chars: int,
                                   max_distance: float, no_vector_reason: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    retriever = MemoryRetriever(store, index)
    for case in cases:
        rid = repo_ids[case.repo]
        visible_ids = {m.id for m in store.visible(rid)}
        gold = {ids[alias] for alias in case.gold_aliases}
        forbidden = {ids[alias] for alias in case.forbidden_aliases}
        for strategy in ("bm25", "dense", "hybrid"):
            started = time.perf_counter()
            mode, degraded, error = strategy, "", ""
            chosen = []
            if strategy != "bm25" and index is None:
                degraded = no_vector_reason or "Memory vector index unavailable."
                mode = "unavailable"
            else:
                try:
                    chosen = await retriever.retrieve_hybrid(
                        case.query, rid, top_k=k, max_chars=max_chars,
                        strategy=strategy, max_distance=max_distance)
                    mode, degraded = retriever.last_mode, retriever.last_degraded
                except Exception as exc:
                    error = f"{type(exc).__name__}: {str(exc)[:200]}"
                    mode = "failed"
            available = not degraded and not error
            got = [m.id for m in chosen] if available else []
            rows = {m.id: m for m in chosen}
            metrics = retrieval_scores(got, gold, k=k) if available else None
            records.append({"query_id": case.query_id, "category": case.category,
                            "query": case.query, "repo": case.repo,
                            "strategy": strategy, "effective_mode": mode,
                            "available": available, "degraded": degraded, "error": error,
                            "gold_ids": sorted(gold), "gold_aliases": case.gold_aliases,
                            "retrieved_ids": got,
                            "retrieved_keys": [rows[mid].key for mid in got],
                            "scope_leakage_count": sum(mid not in visible_ids for mid in got),
                            "stale_recall_count": sum(mid in forbidden for mid in got),
                            "metrics": metrics,
                            "latency_ms": (time.perf_counter() - started) * 1000})
    return records


async def evaluate_agent_cases(repo: Path, settings: Settings, cases: list[AgentCase],
                               ids: dict[str, str], embedding_reason: str,
                               *, provider_factory=None) -> list[dict[str, Any]]:
    """Execute REAL Runtime.run in new sessions; provider_factory is test-only injection."""
    from repopilot.core.runtime import Runtime
    result_rows = []
    for strategy in ("none", "bm25", "dense", "hybrid"):
        for case in cases:
            config = settings.model_copy(deep=True)
            config.memory_enabled = strategy != "none"
            config.memory_auto_extract = False
            config.memory_consolidation_enabled = False
            config.memory_retrieval_strategy = strategy if strategy != "none" else "bm25"
            config.stream = False
            # Don't charge for a chat-model call if its requested retriever is known unavailable.
            if strategy in {"dense", "hybrid"} and embedding_reason:
                result_rows.append({"task_id": case.task_id, "strategy": strategy,
                    "available": False, "degraded": embedding_reason, "status": "skipped",
                    "success": False, "memory_hit": False, "recalled_ids": [],
                    "tool_calls": 0, "tokens": None, "latency_ms": 0, "response": ""})
                continue
            provider = provider_factory(case, strategy) if provider_factory else None
            runtime = Runtime(repo, config, permission="read-only", allow_shell=False, provider=provider,
                              legacy_memory=True)
            started = time.perf_counter()
            try:
                response = await runtime.run(case.prompt, original_user_text=case.prompt)
                state = runtime.session.task
                degraded = runtime.memory_retriever.last_degraded if strategy not in {"none", "bm25"} else ""
                # Empty Dense match is valid; actual embedding failures are not.
                available = not degraded
                answer = response.text.casefold()
                matched = all(p.casefold() in answer for p in case.required_phrases)
                forbidden = any(p.casefold() in answer for p in case.forbidden_phrases)
                success = (response.status == "completed" and matched and not forbidden
                           and (not case.require_zero_tools or state.tool_calls == 0))
                gold = {ids[a] for a in case.gold_aliases}
                recalled = state.recalled_memory_ids
                result_rows.append({"task_id": case.task_id, "strategy": strategy,
                    "available": available, "degraded": degraded, "status": response.status,
                    "success": success if available else False,
                    "memory_hit": gold.issubset(recalled) if strategy != "none" else False,
                    "recalled_ids": recalled, "model_calls": state.model_calls,
                    "tool_calls": state.tool_calls,
                    "tokens": state.tokens if state.usage_known else None,
                    "latency_ms": (time.perf_counter() - started) * 1000,
                    "required_phrases": case.required_phrases,
                    "response": response.text[:4000], "session_id": runtime.session.session_id})
            except Exception as exc:
                result_rows.append({"task_id": case.task_id, "strategy": strategy,
                    "available": True, "degraded": "", "status": "failed",
                    "success": False, "memory_hit": False, "recalled_ids": [],
                    "tool_calls": runtime.session.task.tool_calls, "tokens": None,
                    "latency_ms": (time.perf_counter() - started) * 1000,
                    "error": f"{type(exc).__name__}: {str(exc)[:200]}", "response": ""})
            finally:
                await runtime.close()
    return result_rows


async def evaluate_consolidation_cases(cases: list[ConsolidationCase], output: Path,
                                       settings: Settings, service: EmbeddingService,
                                       *, provider_factory=None) -> list[dict[str, Any]]:
    from repopilot.core.llm import OpenAIProvider
    from repopilot.memory.consolidator import MemoryConsolidator
    rows: list[dict[str, Any]] = []
    for case in cases:
        state = output / "consolidation_states" / case.case_id
        db = SessionStore(state)
        store = MemoryStore(db.db)
        rid = repository_id(output / "fixture_repo")
        old = store.add(scope="project", repo_id=rid, kind="project",
                        key=case.old_key, content=case.old_content)
        provider = provider_factory(case) if provider_factory else OpenAIProvider(settings)
        index = (MemoryVectorIndex(state, service.model, service.embed)
                 if service.client else None)
        retriever = MemoryRetriever(store, index)
        engine = MemoryConsolidator(store, retriever, provider,
            strategy=settings.memory_retrieval_strategy, max_distance=settings.memory_dense_max_distance,
            timeout_seconds=settings.memory_consolidation_timeout_seconds)
        incoming = store.add(scope="project", repo_id=rid, kind="project",
                             key=case.new_key, content=case.new_content, status="candidate",
                             source="model_extracted")
        started = time.perf_counter()
        try:
            plan = await engine.analyze(incoming, rid)
            predicted = dict(plan.relations).get(old.id, "not_retrieved")
            # A genuine unavailable model/index result is not a scored classifier observation.
            available = plan.mode != "degraded"
            if available:
                store.approve(incoming.id, rid, supersede_ids=plan.supersede_ids)
                await retriever.sync_vectors(rid)
            old_after = store.get_visible(old.id, rid)
            actually_superseded = bool(old_after and old_after.status == "superseded")
            found_after = (await retriever.retrieve_hybrid(
                case.old_content, rid, strategy=settings.memory_retrieval_strategy,
                max_distance=settings.memory_dense_max_distance)) if available else []
            old_recalled = any( m.id == old.id for m in found_after)
            old_was_superseded = actually_superseded
            stale_hits = int(old_was_superseded and old_recalled)
            rows.append({"case_id": case.case_id, "expected_relation": case.expected_relation,
                "predicted_relation": predicted, "available": available,
                "mode": plan.mode, "degraded": plan.degraded,
                "superseded_old": actually_superseded, "stale_recall_count": stale_hits,
                "latency_ms": (time.perf_counter() - started) * 1000})
        except Exception as exc:
            rows.append({"case_id": case.case_id, "expected_relation": case.expected_relation,
                "predicted_relation": "failed", "available": False,
                "mode": "failed", "degraded": type(exc).__name__,
                "superseded_old": False, "stale_recall_count": 0,
                "latency_ms": (time.perf_counter() - started) * 1000})
        finally:
            await provider.close()
            db.close()
    return rows


async def run_memory_eval(*, corpus_path: Path, queries_path: Path,
                          output: Path, settings: Settings, k: int = 4,
                          agent_tasks_path: Path | None = None,
                          consolidation_cases_path: Path | None = None,
                          with_agent: bool = False, with_consolidation: bool = False,
                          embedding_service_factory=None,
                          agent_provider_factory=None,
                          consolidation_provider_factory=None) -> dict[str, Any]:
    """Create one new evaluation-owned state; never import a user's session DB.

    Dependency-injection arguments are deliberately absent from the public CLI:
    only unit tests can use fake vectors/LLM, never real-performance reports.
    """
    if not 1 <= k <= 10:
        raise ValueError("Top-K must be 1..10.")
    corpus = load_list(corpus_path, "memories", CorpusEntry)
    cases = load_list(queries_path, "queries", RetrievalCase)
    agent_cases = load_list(agent_tasks_path, "tasks", AgentCase) if agent_tasks_path else []
    consolidation_cases = (load_list(consolidation_cases_path, "cases", ConsolidationCase)
                           if consolidation_cases_path else [])
    if not corpus or not cases:
        raise ValueError("The retrieval corpus and queries must be nonempty.")
    if with_agent and not agent_cases:
        raise ValueError("--with-agent requires --agent-tasks.")
    if with_consolidation and not consolidation_cases:
        raise ValueError("--with-consolidation requires --consolidation-cases.")
    if (with_agent or with_consolidation) and not (agent_provider_factory or consolidation_provider_factory):
        settings.require_model()
    validate_gold(corpus, cases, agent_cases)
    if output.exists():
        raise FileExistsError("Output directory already exists; use a NEW path for an immutable evaluation run.")
    repo = output / "fixture_repo"
    foreign = output / "fixture_foreign_repo"
    repo.mkdir(parents=True)
    foreign.mkdir(parents=True)
    state = output / "state"
    config = settings.model_copy(deep=True)
    config.state_dir = state
    config.memory_auto_extract = False
    config.memory_consolidation_enabled = False
    config.memory_top_k = k
    config.stream = False
    service = embedding_service_factory(config) if embedding_service_factory else EmbeddingService(config)
    db = SessionStore(state)
    try:
        repo_ids = {"primary": repository_id(repo), "foreign": repository_id(foreign)}
        store = MemoryStore(db.db)
        alias_ids = seed_memories(store, corpus, repo_ids)
        index = MemoryVectorIndex(state, service.model, service.embed) if service.client else None
        if index:
            # Populate shared Chroma with another repo's vectors; tests that SQL
            # filters still exclude them despite physical co-residency.
            try:
                await index.reconcile(store.visible(repo_ids["foreign"]), repo_ids["foreign"])
            except Exception:
                # Per-query fallback will record the actual error; never fake scores.
                pass
        retrieval = await evaluate_retrieval_cases(store, index, cases, alias_ids,
            repo_ids, k=k, max_chars=config.memory_max_chars,
            max_distance=config.memory_dense_max_distance, no_vector_reason=service.reason)
        write_json(output / "records.json", retrieval)
        manifest = {"schema_version": 1, "alias_to_memory_id": alias_ids,
                    "repo_ids": repo_ids,
                    "counts": dict(Counter(m.status for m in corpus)),
                    "corpus_path": str(corpus_path.resolve()),
                    "queries_path": str(queries_path.resolve())}
        write_json(output / "manifest.json", manifest)
    except BaseException:
        await service.close()
        raise
    finally:
        db.close()
    failures = retrieval_failure_cases(retrieval)
    write_json(output / "failures.json", failures)
    report: dict[str, Any] = {
        "schema_version": 1, "benchmark": "RepoPilot long-term Memory RAG",
        "k": k, "dataset": {"memory_count": len(corpus), "query_count": len(cases),
                           "agent_task_count": len(agent_cases),
                           "consolidation_case_count": len(consolidation_cases)},
        "config": {"embedding_model": service.model or None,
                   "chat_model": config.model or None,
                   "max_chars": config.memory_max_chars,
                   "dense_max_distance": config.memory_dense_max_distance,
                   "embedding_availability": service.reason or "configured"},
        "retrieval_summary": summarize_retrieval(retrieval, k=k),
        "retrieval_by_category": summarize_retrieval_categories(retrieval, k=k),
        "failure_count": sum((r["metrics"]["recall_at_k"] < 1 if r["gold_ids"] else bool(r["metrics"]["false_recall"]))
                             for r in retrieval if r["available"]),
        "agent_enabled": with_agent, "consolidation_enabled": with_consolidation,
    }
    try:
        if with_agent:
            # If the embedding backend has failed for every retrieval query,
            # skip expensive Dense/Hybrid Agent LLM calls rather than billing
            # users for known BM25 fallback scenarios.
            vector_reason = service.reason
            if (not vector_reason and
                    report["retrieval_summary"]["dense"]["available_queries"] == 0 and
                    report["retrieval_summary"]["hybrid"]["available_queries"] == 0):
                vector_reason = "Dense/Hybrid retrieval failed for every evaluation query."
            agent_results = await evaluate_agent_cases(
                repo, config, agent_cases, alias_ids, vector_reason,
                provider_factory=agent_provider_factory)
            write_json(output / "agent_records.json", agent_results)
            report["agent_summary"] = summarize_agent(agent_results)
        if with_consolidation:
            consolidation_results = await evaluate_consolidation_cases(
                consolidation_cases, output, config, service,
                provider_factory=consolidation_provider_factory)
            write_json(output / "consolidation_records.json", consolidation_results)
            report["consolidation_summary"] = classification_scores(consolidation_results)
        write_json(output / "report.json", report)
        (output / "report.md").write_text(render_markdown(report), encoding="utf-8")
    finally:
        await service.close()
    return report
