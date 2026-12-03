"""Paired retrieval, reranking, and verification benchmarks for RepoPilot."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import shutil
import sys
import sysconfig
import time
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Literal
from urllib.parse import urlsplit

import httpx
from pydantic import Field

from repopilot.config import Settings
from repopilot.core.llm import OpenAIProvider
from repopilot.core.models import StrictModel
from repopilot.core.permissions import Policy
from repopilot.evaluation.memory_metrics import percentile
from repopilot.evaluation.memory_runner import (
    CorpusEntry, EmbeddingService, RetrievalCase, load_list, seed_memories,
    validate_gold, write_json,
)
from repopilot.memory.models import repository_id
from repopilot.memory.retriever import MemoryRetriever, _fit
from repopilot.memory.store import MemoryStore
from repopilot.memory.support import support_messages, supported_ids
from repopilot.memory.vector_index import MemoryVectorIndex, memory_document
from repopilot.rag.chunker import Chunk, chunk_file
from repopilot.rag.retriever import CodeIndex
from repopilot.storage.database import SessionStore


STRATEGIES = ("bm25", "dense", "hybrid")
DATASETS = ("baseline", "expanded")
RERANK_URL = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
RERANK_MODEL = "qwen3.7-text-rerank"
CODE_POOL, CODE_K = 30, 5
MEMORY_POOL, MEMORY_K, MEMORY_CHARS, MEMORY_DISTANCE = 10, 4, 2000, 0.65
QUERY_BATCH_SIZE, RERANK_CONCURRENCY = 4, 6
CPYTHON_SOURCES = (
    "asyncio/queues.py", "asyncio/tasks.py", "asyncio/futures.py", "asyncio/runners.py",
    "asyncio/timeouts.py", "asyncio/locks.py", "asyncio/threads.py", "asyncio/mixins.py",
    "concurrent/futures/_base.py", "concurrent/futures/thread.py", "concurrent/futures/process.py",
    "queue.py", "threading.py", "contextlib.py",
    "http/client.py", "http/server.py", "urllib/request.py", "urllib/parse.py", "urllib/error.py",
    "urllib/response.py", "json/__init__.py", "json/decoder.py", "json/encoder.py",
    "email/parser.py", "email/feedparser.py", "email/message.py", "email/generator.py",
    "email/contentmanager.py", "email/policy.py", "email/header.py",
    "pathlib.py", "tempfile.py", "shutil.py", "zipfile.py", "tarfile.py", "configparser.py",
    "logging/__init__.py", "logging/handlers.py", "logging/config.py",
)


class CodeCase(StrictModel):
    id: str
    category: Literal["identifier", "paraphrase", "disambiguation", "multi_evidence"]
    query: str
    gold: list[tuple[str, str]]


class MemoryCase(StrictModel):
    id: str
    category: Literal["fact", "apply", "multi", "scope_update", "hard_negative", "scope_negative"]
    query: str
    repo: Literal["primary", "foreign"] = "primary"
    gold: list[str]
    forbidden: list[str] = Field(default_factory=list)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_cases(cases: list[CodeCase] | list[MemoryCase]) -> None:
    if not cases or len({case.id for case in cases}) != len(cases):
        raise ValueError("Cases must have unique identifiers.")
    for case in cases:
        if not case.query.strip() or len(case.query) > 1000 or len(set(case.gold)) != len(case.gold):
            raise ValueError(f"Invalid query or duplicate gold in {case.id}.")


def fixture_directory(root: Path, dataset: str) -> Path:
    directory = root / "examples" / "rag_rerank_eval"
    return directory / "expanded" if dataset == "expanded" else directory


def memory_corpus_path(root: Path, dataset: str) -> Path:
    if dataset == "expanded":
        return fixture_directory(root, dataset) / "memory_corpus.json"
    return root / "examples" / "memory_eval_corpus.json"


def stage_code(root: Path, destination: Path, dataset: str = "baseline") -> Policy:
    if dataset == "expanded":
        source = Policy(Path(sysconfig.get_path("stdlib")))
        for relative in CPYTHON_SOURCES:
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source.path(relative), target)
        return Policy(destination)
    sources = {
        "v3": "worker_bench_v3/repos", "light": "worker_bench_v3_light/repos",
        "worker": "worker_eval/repos", "subagent": "subagent_eval/repos",
        "calculator": "buggy_calculator",
    }
    for label, relative in sources.items():
        source = Policy(root / "examples" / relative)
        for path in source.files():
            if path.suffix.lower() in {".py", ".md", ".rst", ".txt"}:
                target = destination / label / path.relative_to(source.root)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
    return Policy(destination)


def load_code_gold(path: Path, chunks: list[Chunk]) -> tuple[list[CodeCase], dict[str, list[Chunk]]]:
    cases = [CodeCase.model_validate(raw) for raw in read_json(path)]
    validate_cases(cases)
    targets = {}
    for case in cases:
        if not 1 <= len(case.gold) <= CODE_K:
            raise ValueError(f"Invalid number of gold ranges in {case.id}.")
        matches = []
        for file, symbol in case.gold:
            found = [c for c in chunks if c.path == file and c.symbol == symbol]
            if len(found) != 1:
                raise ValueError(f"{case.id}: expected one gold range for {file}:{symbol}.")
            matches.append(found[0])
        targets[case.id] = matches
    return cases, targets


def load_memory_cases(corpus_path: Path, path: Path) -> tuple[list[CorpusEntry], list[MemoryCase]]:
    raw = read_json(path)
    corpus = load_list(corpus_path, "memories", CorpusEntry)
    corpus.extend(CorpusEntry.model_validate(item) for item in raw.get("extra_memories", []))
    if len({item.alias for item in corpus}) != len(corpus):
        raise ValueError("Memory aliases must be unique across both fixtures.")
    cases = [MemoryCase.model_validate(item) for item in raw["cases"]]
    validate_cases(cases)
    validate_gold(corpus, [
        RetrievalCase(query_id=c.id, category="semantic", query=c.query, repo=c.repo,
                      gold_aliases=c.gold, forbidden_aliases=c.forbidden)
        for c in cases
    ], [])
    for case in cases:
        negative = case.category in {"hard_negative", "scope_negative"}
        if negative == bool(case.gold) or len(case.gold) > MEMORY_K:
            raise ValueError(f"{case.id}: invalid gold for the category or output budget.")
    return corpus, cases


@dataclass(frozen=True)
class Reranked:
    order: list[int]
    ms: float = 0.0
    tokens: int | None = None
    error: str = ""


class RerankService:
    def __init__(self, client: httpx.AsyncClient):
        self.client = client
        self.semaphore = asyncio.Semaphore(RERANK_CONCURRENCY)

    async def run(self, query: str, documents: list[str], *, kind: str) -> Reranked:
        if not documents:
            return Reranked([])
        instructions = {
            "code": "Retrieve code evidence that locates the exact requested implementation, test, or behaviors. "
                    "Prefer the specified subsystem and preserve evidence for all parts of a multi-part request.",
            "memory": "Retrieve saved facts or rules that directly support the requested fact or action. "
                      "Distinguish repositories, versions, values, and different properties of the same topic.",
        }
        async with self.semaphore:
            start = time.perf_counter()
            try:
                payload = {"model": RERANK_MODEL, "input": {"query": query, "documents": documents},
                           "parameters": {"top_n": len(documents), "instruct": instructions[kind]}}
                response = await self.client.post(RERANK_URL, json=payload)
                if response.status_code in {429, 500, 502, 503, 504}:
                    await asyncio.sleep(0.5)
                    response = await self.client.post(RERANK_URL, json=payload)
                response.raise_for_status()
                data = response.json()
                order = [row["index"] for row in data["output"]["results"]]
                if (len(order) != len(documents) or any(type(i) is not int for i in order)
                        or set(order) != set(range(len(documents)))):
                    raise ValueError("Unexpected reranker output indices.")
                return Reranked(order, (time.perf_counter() - start) * 1000,
                                data.get("usage", {}).get("total_tokens"))
            except httpx.HTTPStatusError as error:
                return Reranked([], error=f"HTTP {error.response.status_code}")
            except (httpx.HTTPError, KeyError, TypeError, ValueError) as error:
                return Reranked([], error=type(error).__name__)


async def run_batches(cases: list, run: Callable[..., Awaitable[dict]], name: str) -> list[dict]:
    rows = []
    for start in range(0, len(cases), QUERY_BATCH_SIZE):
        rows.extend(await asyncio.gather(*(run(c) for c in cases[start:start + QUERY_BATCH_SIZE])))
        if len(rows) % 8 == 0 or len(rows) == len(cases):
            print(f"{name}: {len(rows)}/{len(cases)}", flush=True)
    return rows


def code_labels(chunk: dict, gold: list[Chunk]) -> set[int]:
    return {
        i for i, target in enumerate(gold)
        if chunk["path"] == target.path
        and chunk["start_line"] <= target.start_line and chunk["end_line"] >= target.end_line
    }


def evidence_scores(hits: list[set], gold: set, k: int, *, mrr_cutoff: int) -> dict:
    first_three = set().union(*hits[:3])
    seen = set().union(*hits[:k])
    first = next((i for i, matched in enumerate(hits[:mrr_cutoff], 1) if matched), None)
    available = set().union(*hits)
    return {
        "recall3": len(first_three & gold) / len(gold) if gold else None,
        "complete3": int(gold <= first_three) if gold else None,
        "recall": len(seen & gold) / len(gold) if gold else None,
        "complete": int(gold <= seen) if gold else None,
        "hit1": int(bool(hits and hits[0])) if gold else None,
        f"mrr{mrr_cutoff}": (1 / first if first else 0.0) if gold else None,
        "candidate_recall": len(available & gold) / len(gold) if gold else None,
        "unavailable_evidence": int(not gold <= available) if gold else None,
    }


async def evaluate_code(root: Path, temp: Path, output: Path, settings: Settings,
                        service: RerankService, dataset: str) -> dict:
    fixture = fixture_directory(root, dataset) / "code.json"
    policy = stage_code(root, temp / "code_corpus", dataset)
    reranked_strategies = ("hybrid",) if dataset == "expanded" else STRATEGIES
    embed = EmbeddingService(settings.model_copy(update={"memory_embedding_model": ""}))
    index = CodeIndex(policy, temp / "code_state", embed.model, embed.embed)
    try:
        print("Building the Code RAG fixture index.", flush=True)
        result = await index.build()
        if result["mode"] != "hybrid":
            raise RuntimeError(result["degraded"])
        cases, targets = load_code_gold(fixture, index.chunks)

        async def run(case: CodeCase) -> dict:
            target = targets[case.id]
            arms = {}
            for strategy in STRATEGIES:
                found = await index.search(case.query, limit=CODE_POOL, strategy=strategy)
                chunks = found["results"]
                if found["degraded"] or found["mode"] != strategy:
                    arms[strategy] = {"error": found["degraded"] or "unexpected search mode"}
                    if strategy in reranked_strategies:
                        arms[strategy + "_rerank"] = {"error": "candidate retrieval unavailable"}
                    continue
                labels = [code_labels(chunk, target) for chunk in chunks]
                gold = set(range(len(target)))
                arms[strategy] = {
                    "scores": evidence_scores(labels, gold, CODE_K, mrr_cutoff=10),
                    "pool": [[c["path"], c["symbol"], c["start_line"], c["end_line"]] for c in chunks],
                    "matched_gold": [sorted(hit) for hit in labels],
                }
                if strategy not in reranked_strategies:
                    continue
                ranking = await service.run(case.query, [
                    f"{c['path']}\n{c['symbol']}\n{c['content']}" for c in chunks
                ], kind="code")
                arms[strategy + "_rerank"] = {"error": ranking.error} if ranking.error else {
                    "scores": evidence_scores([labels[i] for i in ranking.order], gold, CODE_K, mrr_cutoff=10),
                    "order": ranking.order, "rerank_ms": ranking.ms, "rerank_tokens": ranking.tokens,
                }
            return {
                **case.model_dump(), "gold_ranges": [[c.path, c.start_line, c.end_line] for c in target],
                "arms": arms,
            }

        rows = await run_batches(cases, run, "Code")
        data = assemble(rows, CODE_K, metric="recall", pairs=[(s, s + "_rerank") for s in reranked_strategies])
        data["setup"] = {"files": len(index.data["files"]), "chunks": result["chunks"],
                         "index_version": result["version"], "fixture_sha256": fingerprint(fixture),
                         "embedding_model": embed.model, "rerank_model": RERANK_MODEL,
                         "candidate_limit": CODE_POOL, "query_batch_size": QUERY_BATCH_SIZE,
                         "dataset": dataset}
        if dataset == "expanded":
            data["setup"]["python_version"] = sys.version.split()[0]
        write_json(output / "code_results.json", data)
        return data
    finally:
        await embed.close()


async def evaluate_memory(root: Path, temp: Path, output: Path, settings: Settings,
                          service: RerankService, dataset: str) -> dict:
    fixture = fixture_directory(root, dataset) / "memory.json"
    corpus_path = memory_corpus_path(root, dataset)
    corpus, cases = load_memory_cases(corpus_path, fixture)
    reranked_strategies = ("hybrid",) if dataset == "expanded" else STRATEGIES
    embed = EmbeddingService(settings)
    support_model = settings.memory_support_model or settings.model
    support_timeout = settings.memory_support_timeout_seconds
    provider = OpenAIProvider(settings)
    database = SessionStore(temp / "memory_state")
    store = MemoryStore(database.db)
    repos = {name: repository_id(temp / name) for name in ("primary", "foreign")}
    ids = seed_memories(store, corpus, repos)
    aliases = {value: key for key, value in ids.items()}
    vectors = MemoryVectorIndex(temp / "memory_state", embed.model, embed.embed)
    retriever = MemoryRetriever(store, vectors)
    try:
        print("Building the Memory RAG fixture index.", flush=True)
        for rid in repos.values():
            await vectors.reconcile(store.visible(rid), rid)

        async def run(case: MemoryCase) -> dict:
            rid = repos[case.repo]
            visible_aliases = {aliases[m.id] for m in store.visible(rid)}
            gold, forbidden = set(case.gold), set(case.forbidden)
            arms = {}

            def collect(records: list, *, available_pool: list) -> dict:
                chosen = _fit([m.id for m in records], records, MEMORY_K, MEMORY_CHARS)
                picked = [aliases[m.id] for m in chosen]
                picked_set = set(picked)
                pool_aliases = {aliases[m.id] for m in available_pool}
                return {"returned": picked, "scores": {
                    **evidence_scores([{a} & gold for a in picked], gold, MEMORY_K, mrr_cutoff=MEMORY_K),
                    "candidate_recall": len(gold & pool_aliases) / len(gold) if gold else None,
                    "unavailable_evidence": int(not gold <= pool_aliases) if gold else None,
                    "false_recall": int(bool(picked)) if not gold else None,
                    "precision": len(picked_set & gold) / len(picked) if picked else None,
                    "out_of_scope": len(picked_set - visible_aliases),
                    "forbidden": len(picked_set & forbidden),
                }}

            for strategy in STRATEGIES:
                found = await retriever._rank(case.query, rid, strategy, MEMORY_DISTANCE)
                if found.degraded:
                    arms[strategy] = {"error": found.degraded}
                    if strategy in reranked_strategies:
                        arms[strategy + "_rerank"] = {"error": "candidate retrieval unavailable"}
                    if strategy == "hybrid":
                        arms["hybrid_support"] = arms["hybrid_rerank_support"] = {
                            "error": "candidate retrieval unavailable",
                        }
                    continue
                pool = found.records[:MEMORY_POOL]
                arms[strategy] = {**collect(pool, available_pool=pool), "pool": [aliases[m.id] for m in pool],
                                  "effective_mode": found.mode}
                if strategy not in reranked_strategies:
                    continue
                ranking = await service.run(case.query, [memory_document(m) for m in pool], kind="memory")
                reordered = [pool[i] for i in ranking.order]
                arms[strategy + "_rerank"] = {"error": ranking.error} if ranking.error else {
                    **collect(reordered, available_pool=pool), "order": ranking.order,
                    "rerank_ms": ranking.ms, "rerank_tokens": ranking.tokens,
                }
                if strategy == "hybrid":
                    # The same verifier decision on the same RRF-ordered pool isolates ranking.
                    start = time.perf_counter()
                    try:
                        accepted = set()
                        if pool:
                            async with asyncio.timeout(support_timeout):
                                reply = await provider.complete(support_messages(case.query, pool), [],
                                                                lambda _: None, model=support_model)
                            accepted = supported_ids(reply, pool)
                        checked = [m for m in pool if m.id in accepted]
                        arms["hybrid_support"] = {
                            **collect(checked, available_pool=pool), "support_ms": (time.perf_counter() - start) * 1000,
                        }
                        arms["hybrid_rerank_support"] = {"error": ranking.error} if ranking.error else {
                            **collect([m for m in reordered if m.id in accepted], available_pool=pool),
                            "rerank_ms": ranking.ms, "rerank_tokens": ranking.tokens,
                        }
                    except Exception as error:
                        arms["hybrid_support"] = arms["hybrid_rerank_support"] = {"error": type(error).__name__}
            return {**case.model_dump(), "arms": arms}

        rows = await run_batches(cases, run, "Memory")
        pairs = [(s, s + "_rerank") for s in reranked_strategies] + [
            ("hybrid", "hybrid_support"), ("hybrid_support", "hybrid_rerank_support"),
        ]
        data = assemble(rows, MEMORY_K, metric="recall", pairs=pairs)
        data["setup"] = {"corpus_records": len(corpus), "states": dict(Counter(m.status for m in corpus)),
                         "fixture_sha256": fingerprint(fixture),
                         "base_corpus_sha256": fingerprint(corpus_path),
                         "embedding_model": embed.model, "rerank_model": RERANK_MODEL,
                         "support_model": support_model, "support_timeout_seconds": support_timeout,
                         "candidate_limit": MEMORY_POOL,
                         "max_chars": MEMORY_CHARS, "dense_max_distance": MEMORY_DISTANCE,
                         "query_batch_size": QUERY_BATCH_SIZE, "dataset": dataset,
                         "visible_records": {name: len(store.visible(rid)) for name, rid in repos.items()}}
        write_json(output / "memory_results.json", data)
        return data
    finally:
        database.close()
        await asyncio.gather(embed.close(), provider.close())


def summarize(rows: list[dict], strategy: str) -> dict:
    arms = [case["arms"][strategy] for case in rows]
    successful = [arm for arm in arms if "scores" in arm]
    scores = [arm["scores"] for arm in successful]
    result = {"available": len(successful), "failed": len(arms) - len(successful)}
    for key in sorted(set().union(*(entry.keys() for entry in scores))):
        values = [entry[key] for entry in scores if entry.get(key) is not None]
        result[key] = mean(values) if values else None
        if key in {"complete", "complete3", "hit1", "false_recall", "out_of_scope", "forbidden", "unavailable_evidence"}:
            result[key + "_count"] = sum(values)
            result[key + "_denominator"] = len(values)
    for key in ("rerank_ms", "support_ms"):
        times = [arm[key] for arm in successful if arm.get(key, 0) > 0]
        if times:
            result[key + "_p95"] = percentile(times, 95)
    result["rerank_tokens"] = sum(arm.get("rerank_tokens") or 0 for arm in successful)
    negatives = [c["arms"][strategy] for c in rows if not c["gold"]]
    if negatives:
        result["valid_empty_count"] = sum(a.get("scores", {}).get("false_recall") == 0 for a in negatives)
        result["valid_empty_denominator"] = len(negatives)
        result["negative_errors"] = sum("error" in a for a in negatives)
    return result


def paired(rows: list[dict], before: str, after: str, metric: str) -> dict:
    scores = []
    for row in rows:
        old = row["arms"][before].get("scores", {}).get(metric)
        new = row["arms"][after].get("scores", {}).get(metric)
        if old is not None and new is not None:
            scores.append((old, new))
    if not scores:
        return {"queries": 0}
    differences = [new - old for old, new in scores]
    direction = -1 if metric == "false_recall" else 1
    rng = random.Random(42)
    samples = [mean(rng.choices(differences, k=len(differences))) for _ in range(2000)]
    return {
        "queries": len(differences), "before": mean(old for old, _ in scores),
        "after": mean(new for _, new in scores), "delta": mean(differences),
        "wins": sum(d * direction > 0 for d in differences), "ties": differences.count(0),
        "losses": sum(d * direction < 0 for d in differences),
        "paired_query_bootstrap_95": [percentile(samples, 2.5), percentile(samples, 97.5)],
    }


def assemble(rows: list[dict], k: int, *, metric: str, pairs: list[tuple[str, str]]) -> dict:
    categories = list(dict.fromkeys(c["category"] for c in rows))
    strategies = list(rows[0]["arms"])
    pairs_by_metric = {
        f"{a}_vs_{b}": {m: paired(rows, a, b, m) for m in (metric, "complete", "complete3", "hit1", "false_recall")}
        for a, b in pairs
    }
    return {
        "top_k": k, "queries": len(rows), "categories": dict(Counter(c["category"] for c in rows)),
        "metrics": {strategy: summarize(rows, strategy) for strategy in strategies},
        "by_category": {
            category: {s: summarize([r for r in rows if r["category"] == category], s) for s in strategies}
            for category in categories
        },
        "by_evidence_count": {
            str(count): {s: summarize([r for r in rows if len(r["gold"]) == count], s) for s in strategies}
            for count in sorted({len(r["gold"]) for r in rows})
        },
        "paired": pairs_by_metric, "cases": rows,
    }


async def run_live(root: Path, output: Path, suite: str, settings: Settings, dataset: str) -> None:
    headers = {"Authorization": "Bearer " + settings.api_key.get_secret_value()}
    with TemporaryDirectory(prefix="repopilot-rag-rerank-", ignore_cleanup_errors=True) as folder:
        async with httpx.AsyncClient(headers=headers, timeout=25) as client:
            service = RerankService(client)
            if suite in {"code", "both"}:
                await evaluate_code(root, Path(folder), output, settings, service, dataset)
            if suite in {"memory", "both"}:
                await evaluate_memory(root, Path(folder), output, settings, service, dataset)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("code", "memory", "both"), default="both")
    parser.add_argument("--dataset", choices=DATASETS, default="baseline")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    root = Path.cwd().resolve()
    data = fixture_directory(root, args.dataset)
    if args.validate_only:
        if args.suite in {"code", "both"}:
            with TemporaryDirectory(prefix="repopilot-rag-labels-") as folder:
                policy = stage_code(root, Path(folder), args.dataset)
                cuts = [chunk for p in policy.files() for chunk in
                        chunk_file(p.relative_to(policy.root).as_posix(), p.read_text(encoding="utf-8"), "validation")]
                cases, _ = load_code_gold(data / "code.json", cuts)
            print(f"Validated {len(cases)} code queries across {len(cuts)} chunks.")
        if args.suite in {"memory", "both"}:
            memory, memory_cases = load_memory_cases(memory_corpus_path(root, args.dataset), data / "memory.json")
            print(f"Validated {len(memory_cases)} memory queries across {len(memory)} records.")
        return
    if args.output is None:
        parser.error("--output is required for an online run")
    settings = Settings.load(root)
    endpoint = urlsplit(settings.base_url)
    if endpoint.scheme != "https" or endpoint.netloc != "dashscope.aliyuncs.com":
        raise ValueError("The live benchmark requires an existing mainland DashScope configuration.")
    settings.require_model()
    args.output.mkdir(parents=True, exist_ok=False)
    asyncio.run(run_live(root, args.output, args.suite, settings, args.dataset))


if __name__ == "__main__":
    main()
