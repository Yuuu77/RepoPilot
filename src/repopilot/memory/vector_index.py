"""Chroma materialized semantic index for SQLite-owned long-term memories.

Only embeddings, opaque memory IDs and scope/fingerprint metadata are written
here. SQLite's active records remain authoritative for every recalled text.
No candidate or superseded memory is ever indexed intentionally.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from repopilot.memory.models import MemoryRecord

MemoryEmbedder = Callable[[list[str]], Awaitable[list[list[float]]]]


def memory_document(record: MemoryRecord) -> str:
    """Use the same fields for semantic indexing as keyword retrieval."""
    return f"{record.key}\n{record.description}\n{record.content}"


def fingerprint(record: MemoryRecord, model: str) -> str:
    payload = json.dumps([model, memory_document(record)], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class MemoryVectorIndex:
    """Best-effort derived index; read/write authority stays in MemoryStore.

    Each reconciliation touches ONLY the current project's memories and the
    global scope. Other repositories' vectors are never scanned or sent to the
    embedding provider. The Chroma collection is shared but always filtered.
    """

    COLLECTION = "repopilot_memories_v1"

    def __init__(self, state_dir: Path, embedding_model: str,
                 embedder: MemoryEmbedder,
                 *, collection_factory: Callable[[], Any] | None = None):
        self.directory = state_dir / "memory_vectors" / "chroma"
        self.embedding_model = embedding_model
        self.embedder = embedder
        self._collection_factory = collection_factory
        self._collection_handle: Any = None
        self._reconcile_lock = asyncio.Lock()

    def collection(self):
        if self._collection_handle is None:
            if self._collection_factory is not None:
                self._collection_handle = self._collection_factory()
            else:
                # Lazy import: installing/running BM25-only RepoPilot must not
                # require Chroma to initialize the MemoryStore or Runtime.
                import chromadb
                from chromadb.config import Settings
                self.directory.mkdir(parents=True, exist_ok=True)
                client = chromadb.PersistentClient(
                    path=str(self.directory),
                    settings=Settings(anonymized_telemetry=False),
                )
                # Inspect the existing collection BEFORE calling get_or_create:
                # some Chroma versions update collection metadata on that call,
                # which would hide a changed model while keeping old dimensions.
                try:
                    existing = client.get_collection(name=self.COLLECTION, embedding_function=None)
                except Exception:
                    existing = None
                if (existing is not None and
                        (existing.metadata or {}).get("embedding_model") != self.embedding_model):
                    client.delete_collection(name=self.COLLECTION)
                    existing = None
                self._collection_handle = existing or client.get_or_create_collection(
                    name=self.COLLECTION, embedding_function=None,
                    metadata={"hnsw:space": "cosine", "embedding_model": self.embedding_model},
                )
        return self._collection_handle

    @staticmethod
    def scope_filter(repo_id: str) -> dict:
        return {"$or": [{"scope": "global"}, {"repo_id": repo_id}]}

    async def reconcile(self, records: list[MemoryRecord], repo_id: str) -> dict[str, int]:
        """Repair missed writes, remove stale IDs, then add changed vectors.

        Called at read time (and after CLI writes) so crash/restart and external
        SQLite mutations cannot resurrect inactive memory in LLM context.
        """
        # Workers share the index. A later reconciliation sees vectors already
        # written by an earlier one, while query embeddings can run concurrently.
        async with self._reconcile_lock:
            return await self._reconcile(records, repo_id)

    async def _reconcile(self, records: list[MemoryRecord], repo_id: str) -> dict[str, int]:
        if any(r.status != "active" or (r.scope == "project" and r.repo_id != repo_id)
               for r in records):
            raise ValueError("Vector reconciliation requires active, visible memories.")
        collection = self.collection()
        existing = collection.get(where=self.scope_filter(repo_id), include=["metadatas"])
        existing_meta = dict(zip(existing.get("ids", []), existing.get("metadatas", []) or []))
        active = {record.id: record for record in records}
        stale = [memory_id for memory_id in existing_meta if memory_id not in active]
        if stale:
            # Delete before any embedding API request: failed indexing must not
            # leave obsolete vectors behind when a memory is forgotten.
            collection.delete(ids=stale)
        changed = [r for r in records if
                   (existing_meta.get(r.id) or {}).get("fingerprint") != fingerprint(r, self.embedding_model)
                   or (existing_meta.get(r.id) or {}).get("scope") != r.scope
                   or (existing_meta.get(r.id) or {}).get("repo_id") != (r.repo_id or "")]
        # Keep batches within the request limits of common OpenAI-compatible
        # embedding services (e.g. Qwen3.7 allows at most 20 texts per call).
        # CLI writes often index one text; evaluation corpora expose this limit.
        embed_batch_size = 10
        for start in range(0, len(changed), embed_batch_size):
            batch = changed[start:start + embed_batch_size]
            vectors = await self.embedder([memory_document(r) for r in batch])
            if len(vectors) != len(batch) or not all(isinstance(v, list) and v for v in vectors):
                raise ValueError("Invalid memory embedding response.")
            collection.upsert(
                ids=[r.id for r in batch],
                embeddings=vectors,
                metadatas=[{"scope": r.scope, "repo_id": r.repo_id or "",
                            "fingerprint": fingerprint(r, self.embedding_model)} for r in batch],
            )
        return {"indexed": len(changed), "removed": len(stale)}

    async def search(self, query: str, records: list[MemoryRecord], repo_id: str,
                     *, max_distance: float = 0.65, limit: int = 50) -> list[str]:
        """Return nearest active, in-scope IDs; no unverified Chroma text is used."""
        await self.reconcile(records, repo_id)
        if not records or not query.strip():
            return []
        vectors = await self.embedder([query[:2000]])
        if len(vectors) != 1 or not vectors[0]:
            raise ValueError("Invalid query embedding response.")
        found = self.collection().query(
            query_embeddings=vectors,
            where=self.scope_filter(repo_id),
            n_results=min(limit, len(records)),
            include=["distances"],
        )
        allowed = {record.id for record in records}
        ids = (found.get("ids") or [[]])[0]
        distances = (found.get("distances") or [[]])[0]
        return [memory_id for memory_id, distance in zip(ids, distances)
                if memory_id in allowed and distance is not None and float(distance) <= max_distance]
