"""Evaluate RepoPilot retrieval on ContextBench and LoCoMo samples."""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import random
import re
import sqlite3
import stat
import time
from array import array
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from zipfile import BadZipFile, ZipFile

import httpx

from repopilot.config import Settings
from repopilot.core.llm import OpenAIProvider, is_retryable_model_error
from repopilot.core.permissions import Policy, hidden_path
from repopilot.evaluation.memory_runner import EmbeddingService, write_json
from repopilot.evaluation.rag_rerank_eval import (
    CODE_K, CODE_POOL, MEMORY_CHARS, MEMORY_DISTANCE, MEMORY_K, MEMORY_POOL, RERANK_MODEL,
    STRATEGIES, RerankService, assemble, evidence_scores, fingerprint, run_batches,
)
from repopilot.memory.models import repository_id
from repopilot.memory.retriever import MemoryRetriever, _fit
from repopilot.memory.store import MemoryStore
from repopilot.memory.support import support_messages, supported_ids
from repopilot.memory.vector_index import MemoryVectorIndex, memory_document
from repopilot.rag.chunker import chunk_file
from repopilot.rag.retriever import CodeIndex
from repopilot.storage.database import SessionStore


CONTEXTBENCH_REPOS = {"pallets/flask", "psf/requests", "pydata/xarray"}
CODE_EXTENSIONS = {".py"}
RETRIEVAL_PAIRS = [("hybrid", "hybrid_rerank")]
MEMORY_PAIRS = [*RETRIEVAL_PAIRS, ("hybrid", "hybrid_support"),
                ("hybrid_support", "hybrid_rerank_support")]


@dataclass(frozen=True)
class ContextCase:
    id: str
    repo: str
    commit: str
    query: str
    gold: tuple[tuple[str, int, int], ...]


@dataclass(frozen=True)
class MemoryCase:
    id: str
    official_category: int
    query: str
    gold: tuple[str, ...]


@dataclass(frozen=True)
class Dialogue:
    id: str
    blocks: list[tuple[tuple[str, ...], str]]
    cases: list[MemoryCase]


def read_context_cases(path: Path) -> list[ContextCase]:
    entries = json.loads(path.read_text(encoding="utf-8"))
    by_id = {}
    for row in entries:
        repo, commit = row["repo"], row["base_commit"]
        if (row["language"].casefold() != "python" or repo not in CONTEXTBENCH_REPOS
                or not re.fullmatch(r"[0-9a-f]{40}", commit)):
            raise ValueError(f"Unexpected ContextBench snapshot: {repo} {commit}.")
        raw = row["gold_context"]
        spans = tuple(sorted({(s["file"], int(s["start_line"]), int(s["end_line"]))
                              for s in (json.loads(raw) if isinstance(raw, str) else raw)}))
        if not spans or any(Path(f).suffix.lower() not in CODE_EXTENSIONS or a < 1 or b < a for f, a, b in spans):
            raise ValueError(f"Invalid gold context for {row['instance_id']}.")
        case = ContextCase(row["instance_id"], repo, commit, row["problem_statement"], spans)
        if not case.query.strip() or case.id in by_id:
            raise ValueError(f"Invalid ContextBench question: {case.id}.")
        by_id[case.id] = case
    if {case.repo for case in by_id.values()} != CONTEXTBENCH_REPOS:
        raise ValueError("ContextBench input must contain all selected repositories.")
    return sorted(by_id.values(), key=lambda c: c.id)


def snapshot_path(directory: Path, repo: str, commit: str) -> Path:
    return directory / "contextbench_snapshots" / f"{repo.replace('/', '__')}-{commit}.zip"


def prepare_code(cases: list[ContextCase], directory: Path) -> None:
    def download(snapshot: tuple[str, str]) -> None:
        repo, commit = snapshot
        target = snapshot_path(directory, repo, commit)
        if target.is_file():
            with ZipFile(target):
                return
        url = f"https://codeload.github.com/{repo}/zip/{commit}"
        for attempt in range(3):
            try:
                result = httpx.get(url, timeout=40, follow_redirects=True)
                result.raise_for_status()
                with ZipFile(io.BytesIO(result.content)) as archive:
                    if not archive.namelist():
                        raise BadZipFile("Empty snapshot archive.")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(result.content)
                return
            except (httpx.HTTPError, BadZipFile):
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)

    snapshots = sorted({(c.repo, c.commit) for c in cases})
    with ThreadPoolExecutor(max_workers=5) as pool:
        for done, _ in enumerate(pool.map(download, snapshots), 1):
            if done % 5 == 0 or done == len(snapshots):
                print(f"ContextBench snapshots: {done}/{len(snapshots)}", flush=True)


def stage_snapshot(archive_path: Path, root: Path) -> Policy:
    root.mkdir(parents=True)
    policy = Policy(root)
    with ZipFile(archive_path) as archive:
        for info in archive.infolist():
            _, _, relative = info.filename.partition("/")
            path = Path(relative)
            if (info.is_dir() or path.suffix.lower() not in CODE_EXTENSIONS or hidden_path(path)
                    or info.file_size > 1_000_000 or stat.S_ISLNK(info.external_attr >> 16)):
                continue
            target = policy.path(relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(info))
    return policy


def load_locomo(path: Path) -> list[Dialogue]:
    data = json.loads(path.read_text(encoding="utf-8"))

    def sessions(sample: dict) -> list[str]:
        return sorted((k for k in sample["conversation"] if re.fullmatch(r"session_\d+", k)),
                      key=lambda k: int(k.split("_")[1]))

    data.sort(key=lambda d: (sum(len(d["conversation"][k]) for k in sessions(d)), d["sample_id"]))
    selected = [data[0], data[len(data) // 2], data[-1]]
    dialogues = []
    for sample in selected:
        sample_id, conversation = sample["sample_id"], sample["conversation"]
        blocks, block_number = [], {}
        for key in sessions(sample):
            turns = conversation[key]
            for start in range(0, len(turns), 2):
                pair = turns[start:start + 2]
                ids = tuple(t["dia_id"] for t in pair)
                lines = [f"Conversation date: {conversation[key + '_date_time']}"]
                for turn in pair:
                    line = f"{turn['speaker']}: {turn['text']}"
                    if turn.get("blip_caption"):
                        line += f" [Image caption: {turn['blip_caption']}]"
                    lines.append(line)
                block_number.update({i: len(blocks) for i in ids})
                blocks.append((ids, "\n".join(lines)))
        if len(blocks) > 500 or len(block_number) != sum(len(ids) for ids, _ in blocks):
            raise ValueError(f"LoCoMo conversation does not fit an isolated MemoryStore: {sample_id}.")

        single, multi, no_answer = [], [], []
        questions_seen = set()
        for i, row in enumerate(sample["qa"]):
            question, category = row["question"], row["category"]
            if question in questions_seen:
                continue
            questions_seen.add(question)
            turns = () if category == 5 else tuple(sorted(set(row.get("evidence", []))))
            if category != 5 and (not turns or not all(t in block_number for t in turns)):
                continue
            case = MemoryCase(f"{sample_id}:{i}", category, question, turns)
            if not turns:
                no_answer.append(case)
            elif len(turns) == 1:
                single.append(case)
            elif 2 <= len({block_number[t] for t in turns}) <= MEMORY_K:
                multi.append(case)
        rng = random.Random(42)
        cases = rng.sample(single, 5) + rng.sample(multi, 9) + rng.sample(no_answer, 6)
        rng.shuffle(cases)
        dialogues.append(Dialogue(sample_id, blocks, cases))
    return dialogues


def code_scores(ranked: list[dict], gold: set[tuple[str, int]]) -> dict:
    paths = {f for f, _ in gold}
    files = [{chunk["path"]} & paths for chunk in ranked]
    lines = [{(chunk["path"], n) for n in range(chunk["start_line"], chunk["end_line"] + 1)}
             for chunk in ranked]
    line_hits = [line_set & gold for line_set in lines]
    seen = set().union(*lines[:CODE_K])
    file_scores = evidence_scores(files, paths, CODE_K, mrr_cutoff=10)
    return {
        **evidence_scores(line_hits, gold, CODE_K, mrr_cutoff=10),
        "recall10": len(set().union(*line_hits[:10])) / len(gold),
        "line_precision": len(seen & gold) / len(seen) if seen else 0.0,
        "file_recall": file_scores["recall"], "file_complete": file_scores["complete"],
        "file_recall10": len(set().union(*files[:10])) / len(paths),
        "file_candidate_recall": file_scores["candidate_recall"],
    }


async def cache_code_embeddings(index: CodeIndex, cases: list[ContextCase], embed: EmbeddingService,
                                cache: sqlite3.Connection) -> None:
    texts = dict.fromkeys(case.query for case in cases)
    for path in index.snapshot():
        try:
            source = index.policy.read(path)
        except UnicodeDecodeError:
            continue
        texts.update(dict.fromkeys(chunk.content for chunk in chunk_file(path, source, "cache")))

    embed.cached.clear()
    pending = []
    for text in texts:
        key = sha256(text.encode("utf-8")).digest()
        cached = cache.execute("SELECT vector FROM vectors WHERE model=? AND digest=?", (embed.model, key)).fetchone()
        if cached is None:
            pending.append((key, text))
        else:
            vector = array("f")
            vector.frombytes(cached[0])
            embed.cached[text] = vector.tolist()
    print(f"Code embeddings: {len(texts) - len(pending)} cached, {len(pending)} to compute.", flush=True)

    async def fetch(batch: list[tuple[bytes, str]]) -> None:
        for attempt in range(5):
            try:
                vectors = await embed.embed([text for _, text in batch])
                break
            except Exception as error:
                if getattr(error, "status_code", None) == 400 and len(batch) > 10:
                    await fetch(batch[:10])
                    await fetch(batch[10:])
                    return
                if attempt == 4 or not is_retryable_model_error(error):
                    raise
                if attempt == 0:
                    print(f"Embedding request retry after {type(error).__name__}.", flush=True)
                await asyncio.sleep(2 ** (attempt + 1))
        with cache:
            cache.executemany("INSERT OR IGNORE INTO vectors VALUES (?,?,?)", (
                (embed.model, key, array("f", v).tobytes()) for (key, _), v in zip(batch, vectors, strict=True)))

    for start in range(0, len(pending), 120):
        wave = pending[start:start + 120]
        await asyncio.gather(*(fetch(wave[i:i + 20]) for i in range(0, len(wave), 20)))
        if start % 960 == 0 or start + len(wave) == len(pending):
            print(f"Code embeddings: {start + len(wave)}/{len(pending)} newly computed.", flush=True)


async def run_contextbench(cases: list[ContextCase], inputs: Path, temp: Path, settings: Settings,
                           service: RerankService, result_path: Path) -> dict:
    snapshots = defaultdict(list)
    for case in cases:
        snapshots[case.repo, case.commit].append(case)
    embed = EmbeddingService(settings.model_copy(update={"memory_embedding_model": ""}))
    rows, indices = [], []
    cache = sqlite3.connect(inputs / "contextbench_embedding_cache.sqlite3")
    cache.execute("CREATE TABLE IF NOT EXISTS vectors (model TEXT NOT NULL, digest BLOB NOT NULL, "
                  "vector BLOB NOT NULL, PRIMARY KEY (model,digest)) WITHOUT ROWID")

    def result() -> dict:
        data = assemble(rows, CODE_K, metric="recall", pairs=RETRIEVAL_PAIRS)
        data["setup"] = {"benchmark": "ContextBench Verified", "snapshots": indices,
                         "input_sha256": fingerprint(inputs / "contextbench_selected_raw.json"),
                         "embedding_model": embed.model, "rerank_model": RERANK_MODEL, "candidate_limit": CODE_POOL,
                         "file_extensions": sorted(CODE_EXTENSIONS), "planned_queries": len(cases)}
        return data

    try:
        for i, ((repo, commit), tasks) in enumerate(snapshots.items(), 1):
            policy = stage_snapshot(snapshot_path(inputs, repo, commit), temp / f"repository-{i}")
            index = CodeIndex(policy, temp / "code_state", embed.model, embed.embed)
            print(f"ContextBench Code index {i}/{len(snapshots)} ({repo}).", flush=True)
            unavailable = ""
            try:
                await cache_code_embeddings(index, tasks, embed, cache)
            except Exception as error:
                if not (is_retryable_model_error(error) or getattr(error, "status_code", None)):
                    raise
                unavailable = f"Embedding unavailable: {type(error).__name__}"
                print(unavailable, flush=True)
                index.embedder = None
            built = await index.build()
            if built["mode"] != "hybrid":
                unavailable = unavailable or built["degraded"]
            indices.append({"repo": repo, "commit": commit, "chunks": built["chunks"],
                            "files": len(index.data["files"]), "version": built["version"], "mode": built["mode"]})
            for case in tasks:
                gold = {(p, n) for p, a, b in case.gold for n in range(a, b + 1)}
                paths = {p for p, _, _ in case.gold}
                row = {"id": case.id, "repo": repo, "commit": commit, "gold": case.gold,
                       "gold_lines": len(gold), "category": "multi_file" if len(paths) > 1 else "single_file",
                       "unindexed_gold_files": sorted(paths - set(index.data["files"])), "arms": {}}
                arms = row["arms"]
                for strategy in STRATEGIES:
                    if strategy != "bm25" and unavailable:
                        arms[strategy] = {"error": unavailable}
                        if strategy == "hybrid":
                            arms["hybrid_rerank"] = {"error": unavailable}
                        continue
                    found = await index.search(case.query, limit=CODE_POOL, strategy=strategy)
                    if found["degraded"]:
                        arms[strategy] = {"error": found["degraded"]}
                        if strategy == "hybrid":
                            arms["hybrid_rerank"] = {"error": found["degraded"]}
                        continue
                    pool = found["results"]
                    arms[strategy] = {"scores": code_scores(pool, gold), "pool": [
                        [c["path"], c["symbol"], c["start_line"], c["end_line"]] for c in pool]}
                    if strategy == "hybrid":
                        sorted_pool = await service.run(case.query, [
                            f"{c['path']}\n{c['symbol']}\n{c['content']}" for c in pool], kind="code")
                        arms["hybrid_rerank"] = {"error": sorted_pool.error} if sorted_pool.error else {
                            "scores": code_scores([pool[j] for j in sorted_pool.order], gold),
                            "order": sorted_pool.order, "rerank_ms": sorted_pool.ms,
                            "rerank_tokens": sorted_pool.tokens}
                rows.append(row)
            write_json(result_path, result())
        return result()
    finally:
        cache.close()
        await embed.close()


async def run_locomo(dialogues: list[Dialogue], inputs: Path, temp: Path, settings: Settings,
                     service: RerankService) -> dict:
    embed = EmbeddingService(settings)
    provider = OpenAIProvider(settings)
    support_model = settings.memory_support_model or settings.model
    support_timeout = settings.memory_support_timeout_seconds
    database = SessionStore(temp / "memory_state")
    store = MemoryStore(database.db)
    vectors = MemoryVectorIndex(temp / "memory_state", embed.model, embed.embed)
    retriever = MemoryRetriever(store, vectors)
    rows = []
    try:
        for dialogue in dialogues:
            repo = repository_id(temp / dialogue.id)
            turn_ids = {}
            for turns, content in dialogue.blocks:
                record = store.add(scope="project", repo_id=repo, kind="reference", key=f"Dialogue {turns[0]}",
                                   content=content, source="explicit_user", status="active")
                turn_ids[record.id] = turns
            records = store.visible(repo)
            assert {item.id for item in records} == set(turn_ids)
            print(f"LoCoMo index {dialogue.id}: {len(records)} records.", flush=True)
            await vectors.reconcile(records, repo)

            async def query(case: MemoryCase) -> dict:
                gold = set(case.gold)
                arms = {}

                def collect(ordered: list, pool: list, *, rank_cutoffs: bool = False) -> dict:
                    chosen = _fit([m.id for m in ordered], ordered, MEMORY_K, MEMORY_CHARS)
                    available = set().union(*(turn_ids[m.id] for m in pool))
                    seen = set().union(*(turn_ids[m.id] for m in chosen))
                    labels = [set(turn_ids[m.id]) & gold for m in chosen]
                    scores = {
                        **evidence_scores(labels, gold, MEMORY_K, mrr_cutoff=MEMORY_K),
                        "candidate_recall": len(gold & available) / len(gold) if gold else None,
                        "unavailable_evidence": int(not gold <= available) if gold else None,
                        "precision": len(gold & seen) / len(seen) if seen else None,
                        "false_recall": int(bool(chosen)) if not gold else None,
                    }
                    if rank_cutoffs:
                        for k in (5, 10):
                            hit = set().union(*(turn_ids[m.id] for m in ordered[:k])) & gold
                            scores[f"recall{k}"] = len(hit) / len(gold) if gold else None
                    return {"returned": [turn_ids[m.id] for m in chosen], "scores": scores}

                for strategy in STRATEGIES:
                    found = await retriever._rank(case.query, repo, strategy, MEMORY_DISTANCE)
                    if found.degraded:
                        arms[strategy] = {"error": found.degraded}
                        if strategy == "hybrid":
                            for s in ("hybrid_rerank", "hybrid_support", "hybrid_rerank_support"):
                                arms[s] = {"error": found.degraded}
                        continue
                    pool = found.records[:MEMORY_POOL]
                    arms[strategy] = {**collect(pool, pool, rank_cutoffs=True), "pool": [turn_ids[m.id] for m in pool]}
                    if strategy != "hybrid":
                        continue
                    order = await service.run(case.query, [memory_document(m) for m in pool], kind="memory")
                    sorted_pool = [pool[i] for i in order.order]
                    arms["hybrid_rerank"] = {"error": order.error} if order.error else {
                        **collect(sorted_pool, pool, rank_cutoffs=True), "order": order.order, "rerank_ms": order.ms,
                        "rerank_tokens": order.tokens}
                    started = time.perf_counter()
                    try:
                        accepted = set()
                        if pool:
                            async with asyncio.timeout(support_timeout):
                                reply = await provider.complete(support_messages(case.query, pool), [],
                                                                lambda _: None, model=support_model)
                            accepted = supported_ids(reply, pool)
                        checked = [m for m in pool if m.id in accepted]
                        arms["hybrid_support"] = {
                            **collect(checked, pool), "support_ms": (time.perf_counter() - started) * 1000}
                        arms["hybrid_rerank_support"] = {"error": order.error} if order.error else {
                            **collect([m for m in sorted_pool if m.id in accepted], pool), "rerank_ms": order.ms}
                    except Exception as error:
                        arms["hybrid_support"] = arms["hybrid_rerank_support"] = {"error": type(error).__name__}
                return {"id": case.id, "gold": case.gold, "dialogue": dialogue.id,
                        "official_category": case.official_category,
                        "category": "multi_turn" if len(gold) > 1 else "single_turn" if gold else "no_answer",
                        "arms": arms}

            rows.extend(await run_batches(dialogue.cases, query, dialogue.id))
        data = assemble(rows, MEMORY_K, metric="recall", pairs=MEMORY_PAIRS)
        data["setup"] = {"benchmark": "LoCoMo", "input_sha256": fingerprint(inputs / "locomo10.json"),
                         "revision": (inputs / "locomo_revision.txt").read_text(encoding="ascii").strip(),
                         "dialogue_records": {d.id: len(d.blocks) for d in dialogues}, "candidate_limit": MEMORY_POOL,
                         "embedding_model": embed.model, "rerank_model": RERANK_MODEL, "support_model": support_model,
                         "support_timeout_seconds": support_timeout, "distance": MEMORY_DISTANCE, "max_chars": MEMORY_CHARS}
        return data
    finally:
        database.close()
        await asyncio.gather(embed.close(), provider.close())


async def run(settings: Settings, args: argparse.Namespace, cases: list[ContextCase], dialogues: list[Dialogue]) -> None:
    headers = {"Authorization": "Bearer " + settings.api_key.get_secret_value()}
    with TemporaryDirectory(prefix="repopilot-public-rag-", ignore_cleanup_errors=True) as folder:
        async with httpx.AsyncClient(headers=headers, timeout=25) as client:
            service = RerankService(client)
            if cases:
                await run_contextbench(cases, args.inputs, Path(folder), settings, service,
                                       args.output / "contextbench_results.json")
            if dialogues:
                result = await run_locomo(dialogues, args.inputs, Path(folder), settings, service)
                write_json(args.output / "locomo_results.json", result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("code", "memory", "both"), default="both")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prepare-code", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    need_code = args.prepare_code or args.suite in {"code", "both"}
    cases = read_context_cases(args.inputs / "contextbench_selected_raw.json") if need_code else []
    if args.prepare_code:
        prepare_code(cases, args.inputs)
        return
    dialogues = load_locomo(args.inputs / "locomo10.json") if args.suite in {"memory", "both"} else []
    if args.validate_only:
        print(f"ContextBench {len(cases)} issues, LoCoMo {sum(len(d.cases) for d in dialogues)} questions.")
        for dialogue in dialogues:
            print(dialogue.id, len(dialogue.blocks), Counter(len(c.gold) for c in dialogue.cases))
        return
    if args.output is None:
        parser.error("--output is required for an online run")
    settings = Settings.load()
    configured = urlsplit(settings.base_url)
    if configured.scheme != "https" or configured.netloc != "dashscope.aliyuncs.com":
        raise ValueError("The live benchmark requires an existing mainland DashScope configuration.")
    settings.require_model()
    args.output.mkdir(parents=True, exist_ok=False)
    asyncio.run(run(settings, args, cases, dialogues))


if __name__ == "__main__":
    main()
