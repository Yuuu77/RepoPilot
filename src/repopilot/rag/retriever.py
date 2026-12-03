from __future__ import annotations

import hashlib
import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from pathlib import Path

from rank_bm25 import BM25Plus

from repopilot.core.permissions import Policy
from repopilot.rag.chunker import Chunk, chunk_file
from repopilot.tools.edit_tools import digest

Embedder = Callable[[list[str]], Awaitable[list[list[float]]]]


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]", text.lower())
    return words or ["<empty>"]


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, index in enumerate(ranking, 1):
            scores[index] = scores.get(index, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class CodeIndex:
    def __init__(self, policy: Policy, state_dir: Path, embedding_model: str = "",
                 embedder: Embedder | None = None):
        self.policy, self.embedding_model, self.embedder = policy, embedding_model, embedder
        repo_id = digest(str(policy.root).encode())[:24]
        self.directory = state_dir / "indices" / repo_id
        self.path = self.directory / "index.json"
        self.data: dict = {}
        self.chunks: list[Chunk] = []
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
            self.chunks = [Chunk(**c) for c in self.data["chunks"]]

    def snapshot(self) -> dict[str, str]:
        files, total = {}, 0
        for p in self.policy.files():
            if p.suffix.lower() not in {".py", ".md", ".rst", ".txt"} or p.stat().st_size > 1_000_000:
                continue
            total += p.stat().st_size
            if total > 100_000_000:
                raise ValueError("Index source exceeds 100 MB; narrow the workspace.")
            files[p.relative_to(self.policy.root).as_posix()] = digest(p.read_bytes())
        return files

    @property
    def stale(self) -> bool:
        return not self.data or self.snapshot() != self.data.get("files") or self.data.get("invalidated", False)

    def invalidate(self) -> None:
        if self.data:
            self.data["invalidated"] = True
            self.path.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")

    def collection(self, name: str):
        import chromadb
        from chromadb.config import Settings
        client = chromadb.PersistentClient(path=str(self.directory / "chroma"),
                                           settings=Settings(anonymized_telemetry=False))
        return client.get_or_create_collection(name=name, embedding_function=None,
                                               metadata={"hnsw:space": "cosine"})

    async def build(self) -> dict:
        files = self.snapshot()
        version = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        chunks = []
        for path in files:
            await asyncio.sleep(0)
            try:
                chunks.extend(chunk_file(path, self.policy.read(path), version))
            except UnicodeDecodeError:
                continue
            if len(chunks) > 10000:
                raise ValueError("Index exceeds 10,000 chunks; narrow the workspace.")
        mode, reason, collection_name = "bm25", "Embedding model not configured", ""
        if self.embedder and self.embedding_model and chunks:
            try:
                collection_name = "rp_" + digest((version + self.embedding_model).encode())[:24]
                collection = self.collection(collection_name)
                # Some OpenAI-compatible embedding models accept only 10 texts per request.
                embed_batch_size = 10
                for start in range(0, len(chunks), embed_batch_size):
                    batch = chunks[start:start + embed_batch_size]
                    vectors = await self.embedder([c.content for c in batch])
                    if len(vectors) != len(batch):
                        raise ValueError("Invalid embedding response.")
                    collection.upsert(ids=[c.chunk_id for c in batch], embeddings=vectors,
                                      documents=[c.content for c in batch])
                mode, reason = "hybrid", ""
            except Exception as error:
                # Do not print provider errors which may contain credentials.
                mode, reason, collection_name = "bm25", f"Embedding unavailable: {type(error).__name__}", ""
        if files != self.snapshot():
            raise ValueError("Repository changed during indexing; retry.")
        self.chunks = chunks
        self.data = {"repo": str(self.policy.root), "version": version, "files": files,
                     "mode": mode, "reason": reason, "collection": collection_name,
                     "embedding_model": self.embedding_model,
                     "chunks": [c.model_dump() for c in chunks]}
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")
        return {"chunks": len(chunks), "version": version, "mode": mode, "degraded": reason}

    async def search(self, query: str, limit: int = 5, strategy: str = "hybrid") -> dict:
        if self.stale:
            return {"results": [], "mode": "unavailable", "degraded": "Missing or stale index; run /index."}
        if not self.chunks:
            return {"results": [], "mode": "bm25", "degraded": "Index is empty."}
        corpus = [tokenize(c.content + " " + c.path + " " + c.symbol) for c in self.chunks]
        scores = BM25Plus(corpus).get_scores(tokenize(query))
        terms = set(tokenize(query))
        keyword = sorted((i for i, words in enumerate(corpus) if terms.intersection(words)),
                         key=lambda i: (-scores[i], i))[:50]
        dense: list[int] = []
        reason = self.data.get("reason", "")
        if strategy in {"dense", "hybrid"}:
            if (self.data["mode"] == "hybrid" and self.embedder
                    and self.embedding_model == self.data["embedding_model"]):
                try:
                    vectors = await self.embedder([query])
                    found = self.collection(self.data["collection"]).query(query_embeddings=vectors,
                                                                         n_results=min(50, len(self.chunks)))
                    lookup = {c.chunk_id: i for i, c in enumerate(self.chunks)}
                    dense = [lookup[cid] for cid in found["ids"][0]]
                except Exception as error:
                    reason = f"Embedding unavailable: {type(error).__name__}"
            else:
                reason = reason or "Dense index unavailable or embedding model changed."
        if strategy == "dense" and not dense:
            return {"results": [], "mode": "unavailable", "degraded": reason}
        rankings = [dense] if strategy == "dense" else ([keyword, dense] if dense else [keyword])
        ranked = rrf(rankings)[:limit]
        return {"results": [dict(self.chunks[i].model_dump(), score=score) for i, score in ranked],
                "mode": "hybrid" if dense and strategy == "hybrid" else strategy if dense else "bm25",
                "degraded": reason if strategy != "bm25" else ""}
