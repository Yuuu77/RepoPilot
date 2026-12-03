from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from uuid import uuid4
from pathlib import Path

from repopilot.core.events import Event
from repopilot.core.models import Session, now


class SessionStore:
    def __init__(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(directory / "sessions.sqlite3")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY, repo TEXT NOT NULL, updated TEXT NOT NULL,
                data TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS events (
                seq INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
                data TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS events_session ON events(session_id, seq);
            CREATE TABLE IF NOT EXISTS checkpoints (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                repo TEXT NOT NULL,
                patch_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                state TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS checkpoints_history
                ON checkpoints(session_id, repo, state, created_at);
            CREATE TABLE IF NOT EXISTS checkpoint_files (
                checkpoint_id TEXT NOT NULL REFERENCES checkpoints(id) ON DELETE CASCADE,
                path TEXT NOT NULL,
                before_exists INTEGER NOT NULL,
                before_bytes BLOB,
                before_mode INTEGER,
                after_sha256 TEXT,
                PRIMARY KEY (checkpoint_id, path)
            );
            -- S09 long-term Memory: separate from Session.task and S08 history.
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                scope TEXT NOT NULL CHECK (scope IN ('global','project')),
                repo_id TEXT,
                kind TEXT NOT NULL CHECK (kind IN ('user','feedback','project','reference')),
                memory_key TEXT NOT NULL,
                description TEXT NOT NULL,
                content TEXT NOT NULL,
                source TEXT NOT NULL CHECK (source IN ('explicit_user','verified_tool','model_extracted')),
                source_session_id TEXT,
                status TEXT NOT NULL CHECK (status IN ('candidate','active','superseded')),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                CHECK ((scope='global' AND repo_id IS NULL) OR
                       (scope='project' AND repo_id IS NOT NULL))
            );
            CREATE INDEX IF NOT EXISTS memories_scope
                ON memories(scope, repo_id, status, updated_at);
            CREATE UNIQUE INDEX IF NOT EXISTS memories_one_active_key
                ON memories(scope, COALESCE(repo_id, ''), memory_key)
                WHERE status='active';
            CREATE UNIQUE INDEX IF NOT EXISTS memories_one_candidate_key
                ON memories(scope, COALESCE(repo_id, ''), memory_key)
                WHERE status='candidate';
        """)

    def save(self, session: Session) -> None:
        session.updated_at = now()
        with self.db:
            self.db.execute("INSERT INTO sessions VALUES (?, ?, ?, ?) "
                            "ON CONFLICT(id) DO UPDATE SET updated=excluded.updated, data=excluded.data",
                            (session.session_id, session.repo, session.updated_at,
                             session.model_dump_json()))

    def load(self, session_id: str) -> Session:
        row = self.db.execute("SELECT data FROM sessions WHERE id=?", (session_id,)).fetchone()
        if not row:
            raise ValueError("Unknown session ID; use /sessions.")
        data = json.loads(row[0])
        if data.get("mode", "single") != "single":
            raise ValueError("Saved multi-agent sessions are no longer supported; start a new single-agent session.")
        task = data.get("task", {})
        for field in ("plan", "diagnosis", "review"):
            task.pop(field, None)
        task["stage"] = "coding"
        return Session.model_validate(data)

    def list(self, repo: str | None = None) -> list[dict]:
        rows = self.db.execute("SELECT id, repo, updated FROM sessions "
                               "WHERE (? IS NULL OR repo=?) ORDER BY updated DESC LIMIT 100",
                               (repo, repo)).fetchall()
        return [dict(zip(("session_id", "repo", "updated"), row)) for row in rows]

    def event(self, event: Event) -> None:
        with self.db:
            self.db.execute("INSERT INTO events(session_id, data) VALUES (?, ?)",
                            (event.session_id, event.model_dump_json()))

    def events(self, session_id: str) -> list[dict]:
        return [Event.model_validate_json(row[0]).model_dump() for row in
                self.db.execute("SELECT data FROM events WHERE session_id=? ORDER BY seq",
                                (session_id,))]

    def create_checkpoint(self, session_id: str, repo: str, patch_id: str,
                          snapshots: list[dict]) -> str:
        """Durably save original bytes before touching any worktree file."""
        checkpoint_id = uuid4().hex
        with self.db:
            self.db.execute(
                "INSERT INTO checkpoints VALUES (?, ?, ?, ?, ?, ?)",
                (checkpoint_id, session_id, repo, patch_id, now(), "prepared"))
            self.db.executemany(
                "INSERT INTO checkpoint_files VALUES (?, ?, ?, ?, ?, ?)",
                [(checkpoint_id, item["path"], int(item["before"] is not None),
                  item["before"], item["before_mode"], item["after_sha256"])
                 for item in snapshots])
        return checkpoint_id

    def checkpoint_transition(self, checkpoint_id: str, old: str, new: str) -> None:
        with self.db:
            cursor = self.db.execute(
                "UPDATE checkpoints SET state=? WHERE id=? AND state=?",
                (new, checkpoint_id, old))
            if cursor.rowcount != 1:
                raise PermissionError(f"Checkpoint state changed; expected {old}.")

    def latest_checkpoint(self, session_id: str, repo: str) -> dict | None:
        row = self.db.execute(
            "SELECT id, patch_id, created_at FROM checkpoints "
            "WHERE session_id=? AND repo=? AND state='applied' "
            "ORDER BY created_at DESC, rowid DESC LIMIT 1",
            (session_id, repo)).fetchone()
        return dict(zip(("id", "patch_id", "created_at"), row)) if row else None

    def checkpoint_snapshots(self, checkpoint_id: str, session_id: str,
                             repo: str, expected_state: str = "applied") -> list[dict]:
        row = self.db.execute(
            "SELECT state FROM checkpoints WHERE id=? AND session_id=? AND repo=?",
            (checkpoint_id, session_id, repo)).fetchone()
        if not row or row[0] != expected_state:
            raise PermissionError("Checkpoint is not available for undo in this session.")
        rows = self.db.execute(
            "SELECT path, before_exists, before_bytes, before_mode, after_sha256 "
            "FROM checkpoint_files WHERE checkpoint_id=? ORDER BY path", (checkpoint_id,)).fetchall()
        return [{"path": path, "before": before if existed else None,
                 "before_mode": mode, "after_sha256": after}
                for path, existed, before, mode, after in rows]

    def checkpoints(self, session_id: str, repo: str, limit: int = 50) -> list[dict]:
        rows = self.db.execute(
            "SELECT c.id, c.patch_id, c.created_at, c.state, COUNT(f.path) "
            "FROM checkpoints AS c JOIN checkpoint_files AS f ON f.checkpoint_id=c.id "
            "WHERE c.session_id=? AND c.repo=? "
            "GROUP BY c.id ORDER BY c.created_at DESC, c.rowid DESC LIMIT ?",
            (session_id, repo, limit)).fetchall()
        return [dict(zip(("id", "patch_id", "created_at", "state", "files"), row)) for row in rows]

    def prune_checkpoints(self, days: int = 7, per_session: int = 20,
                          max_bytes: int = 500_000_000) -> None:
        """Best-effort GC; never delete unfinished apply/undo transactions."""
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        with self.db:
            # Checkpoints older than retention are no longer available for undo.
            self.db.execute(
                "DELETE FROM checkpoints WHERE created_at < ? "
                "AND state IN ('applied', 'undone')", (cutoff,))
            sessions = self.db.execute(
                "SELECT DISTINCT session_id FROM checkpoints").fetchall()
            for (session_id,) in sessions:
                rows = self.db.execute(
                    "SELECT id FROM checkpoints WHERE session_id=? "
                    "AND state IN ('applied','undone') ORDER BY created_at DESC, rowid DESC",
                    (session_id,)).fetchall()
                for (checkpoint_id,) in rows[per_session:]:
                    self.db.execute("DELETE FROM checkpoints WHERE id=?", (checkpoint_id,))
            candidates = self.db.execute(
                "SELECT c.id, COALESCE(SUM(LENGTH(f.before_bytes)),0) "
                "FROM checkpoints c JOIN checkpoint_files f ON f.checkpoint_id=c.id "
                "WHERE c.state IN ('applied','undone') "
                "GROUP BY c.id ORDER BY c.created_at, c.rowid").fetchall()
            size = sum(row[1] for row in candidates)
            for checkpoint_id, bytes_used in candidates:
                if size <= max_bytes:
                    break
                self.db.execute("DELETE FROM checkpoints WHERE id=?", (checkpoint_id,))
                size -= bytes_used

    def close(self) -> None:
        self.db.close()
