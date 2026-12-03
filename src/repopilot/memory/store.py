"""Memory lifecycle and privacy-sensitive SQLite operations.

All queries are scoped to the invoking repository or its visible global memories.
The same connection is shared with SessionStore; SQLite is the source of truth.
"""
from __future__ import annotations

import sqlite3

from repopilot.core.models import now
from repopilot.memory.models import (MemoryRecord, automatic_key, check_memory_text,
                                     normalized_key)


class MemoryStore:
    def __init__(self, db: sqlite3.Connection):
        self.db = db

    @staticmethod
    def _record(row: sqlite3.Row | tuple) -> MemoryRecord:
        cols = ("id", "scope", "repo_id", "kind", "key", "description", "content",
                "source", "source_session_id", "status", "created_at", "updated_at")
        return MemoryRecord.model_validate(dict(zip(cols, row)))

    def visible(self, repo_id: str, *, include_candidates: bool = False,
                limit: int = 500) -> list[MemoryRecord]:
        statuses = ("active", "candidate") if include_candidates else ("active",)
        rows = self.db.execute(
            "SELECT id,scope,repo_id,kind,memory_key,description,content,source,"
            "source_session_id,status,created_at,updated_at FROM memories "
            "WHERE status IN (" + ",".join("?" for _ in statuses) + ") "
            "AND ((scope='project' AND repo_id=?) OR (scope='global' AND repo_id IS NULL)) "
            "ORDER BY updated_at DESC,id LIMIT ?",
            (*statuses, repo_id, limit),
        ).fetchall()
        return [self._record(row) for row in rows]

    def get_visible(self, memory_id: str, repo_id: str, *, active_only: bool = False) -> MemoryRecord | None:
        row = self.db.execute(
            "SELECT id,scope,repo_id,kind,memory_key,description,content,source,"
            "source_session_id,status,created_at,updated_at FROM memories "
            "WHERE id=? AND ((scope='project' AND repo_id=?) OR "
            "(scope='global' AND repo_id IS NULL))" + (" AND status='active'" if active_only else ""),
            (memory_id, repo_id),
        ).fetchone()
        return self._record(row) if row else None

    def by_ids(self, ids: list[str], repo_id: str) -> list[MemoryRecord]:
        # Preserve the per-task relevance selection order and never resurrect
        # superseded, deleted, or out-of-scope records after /resume.
        result = []
        for memory_id in ids[:10]:
            record = self.get_visible(memory_id, repo_id, active_only=True)
            if record and record not in result:
                result.append(record)
        return result

    def _supersede_related(self, ids: list[str] | tuple[str, ...], *,
                           scope: str, repo_id: str | None, new_key: str) -> None:
        """Transition model-selected old IDs in the SAME scope, transactionally.

        The model cannot supply an arbitrary ID to modify another project's or
        global memory. Reject a stale decision rather than corrupt state.
        Must be called inside the surrounding SQLite write transaction.
        """
        if len(ids) != len(set(ids)) or len(ids) > 12:
            raise ValueError("Invalid consolidation ID set.")
        for old_id in ids:
            row = self.db.execute(
                "SELECT scope,repo_id,memory_key,status FROM memories WHERE id=?", (old_id,)
            ).fetchone()
            if (row is None or row[0] != scope or row[1] != repo_id
                    or row[2] == new_key or row[3] != "active"):
                raise ValueError("Stale or out-of-scope consolidation decision.")
        for old_id in ids:
            result = self.db.execute(
                "UPDATE memories SET status='superseded',updated_at=? WHERE id=? "
                "AND scope=? AND COALESCE(repo_id,'')=COALESCE(?, '') AND status='active'",
                (now(), old_id, scope, repo_id),
            )
            if result.rowcount != 1:
                raise ValueError("Consolidation decision changed concurrently.")

    def add(self, *, scope: str, repo_id: str | None, kind: str, content: str,
            description: str | None = None, key: str | None = None,
            source: str = "explicit_user", source_session_id: str | None = None,
            status: str = "active",
            supersede_ids: list[str] | tuple[str, ...] = ()) -> MemoryRecord:
        # Model validation runs before any mutation. No partial writes on error.
        content = check_memory_text(content)
        candidate = MemoryRecord(scope=scope, repo_id=repo_id, kind=kind,
            content=content, key=normalized_key(key) if key else automatic_key(content),
            description=description or content[:200], source=source,
            source_session_id=source_session_id, status=status)
        with self.db:
            scope_params = (candidate.scope, candidate.repo_id, candidate.key)
            current = self.db.execute(
                "SELECT id,content FROM memories WHERE scope=? AND "
                "COALESCE(repo_id,'')=COALESCE(?, '') AND memory_key=? "
                "AND status='active'",
                scope_params,
            ).fetchone()
            pending = self.db.execute(
                "SELECT id,content FROM memories WHERE scope=? AND "
                "COALESCE(repo_id,'')=COALESCE(?, '') AND memory_key=? "
                "AND status='candidate'",
                scope_params,
            ).fetchone()
            if candidate.status == "active":
                self._supersede_related(supersede_ids, scope=candidate.scope,
                                        repo_id=candidate.repo_id, new_key=candidate.key)
                # Explicit user input wins over any unreviewed model proposal.
                if current and current[1] == candidate.content:
                    self.db.execute(
                        "DELETE FROM memories WHERE scope=? AND COALESCE(repo_id,'')=COALESCE(?, '') "
                        "AND memory_key=? AND status='candidate'", scope_params)
                    result = self.get_visible(current[0], repo_id or "")
                    assert result is not None
                    return result
                self.db.execute(
                    "UPDATE memories SET status='superseded',updated_at=? "
                    "WHERE scope=? AND COALESCE(repo_id,'')=COALESCE(?, '') "
                    "AND memory_key=? AND status='active'", (now(), *scope_params))
                self.db.execute(
                    "DELETE FROM memories WHERE scope=? AND COALESCE(repo_id,'')=COALESCE(?, '') "
                    "AND memory_key=? AND status='candidate'", scope_params)
            else:
                # Model proposals never supersede confirmed user knowledge.
                if current and current[1] == candidate.content:
                    result = self.get_visible(current[0], repo_id or "")
                    assert result is not None
                    return result
                if pending and pending[1] == candidate.content:
                    result = self.get_visible(pending[0], repo_id or "")
                    assert result is not None
                    return result
                self.db.execute(
                    "DELETE FROM memories WHERE scope=? AND COALESCE(repo_id,'')=COALESCE(?, '') "
                    "AND memory_key=? AND status='candidate'", scope_params)
            self.db.execute(
                "INSERT INTO memories(id,scope,repo_id,kind,memory_key,description,content,"
                "source,source_session_id,status,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (candidate.id, candidate.scope, candidate.repo_id, candidate.kind,
                 candidate.key, candidate.description, candidate.content, candidate.source,
                 candidate.source_session_id, candidate.status, candidate.created_at,
                 candidate.updated_at),
            )
        return candidate

    def approve(self, memory_id: str, repo_id: str, *,
                supersede_ids: list[str] | tuple[str, ...] = ()) -> MemoryRecord:
        record = self.get_visible(memory_id, repo_id)
        if record is None or record.status != "candidate":
            raise ValueError("Unknown or non-candidate memory for this repository.")
        with self.db:
            self._supersede_related(supersede_ids, scope=record.scope,
                                    repo_id=record.repo_id, new_key=record.key)
            self.db.execute(
                "UPDATE memories SET status='superseded',updated_at=? "
                "WHERE scope=? AND COALESCE(repo_id,'')=COALESCE(?, '') "
                "AND memory_key=? AND status='active'",
                (now(), record.scope, record.repo_id, record.key),
            )
            self.db.execute("UPDATE memories SET status='active',updated_at=? WHERE id=?",
                            (now(), memory_id))
        approved = self.get_visible(memory_id, repo_id, active_only=True)
        assert approved is not None
        return approved

    def reject(self, memory_id: str, repo_id: str) -> None:
        record = self.get_visible(memory_id, repo_id)
        if record is None or record.status != "candidate":
            raise ValueError("Unknown or non-candidate memory for this repository.")
        with self.db:
            self.db.execute("DELETE FROM memories WHERE id=?", (memory_id,))

    def forget(self, memory_id: str, repo_id: str) -> int:
        record = self.get_visible(memory_id, repo_id)
        if record is None:
            raise ValueError("Unknown memory ID for this repository.")
        # A request to forget erases every version of the same memory key,
        # not merely an inactive/superseded pointer.
        with self.db:
            result = self.db.execute(
                "DELETE FROM memories WHERE scope=? AND COALESCE(repo_id,'')=COALESCE(?, '') "
                "AND memory_key=?",
                (record.scope, record.repo_id, record.key),
            )
        return result.rowcount
