"""File-backed long-term memory with a generated Markdown catalog."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from repopilot.core.models import now
from repopilot.memory.models import (MemoryMetadata, MemoryRecord, automatic_key,
                                     check_memory_text, normalized_key)
from repopilot.memory.store import MemoryStore


_MEMORY_ID = re.compile(r"[a-zA-Z0-9_-]{1,128}")
_INDEX = "MEMORY.md"
_MIGRATION = ".sqlite-imported"
_JOURNAL = ".memory-transaction.json"


class MemoryCatalogEntry(MemoryMetadata):
    revision: str


@contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    """Serialize writers and readers across processes, including crash recovery."""
    with path.open("a+b") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _record_filename(memory_id: str) -> str:
    if not _MEMORY_ID.fullmatch(memory_id) or memory_id.casefold() == "memory":
        raise ValueError("Invalid Markdown memory ID.")
    return memory_id + ".md"


def _document(record: MemoryRecord) -> str:
    # JSON string scalars are also valid YAML and preserve multiline descriptions.
    metadata = record.model_dump(exclude={"content"})
    header = "\n".join(f"{name}: {json.dumps(value, ensure_ascii=False)}"
                       for name, value in metadata.items())
    return f"---\n{header}\n---\n\n{record.content}\n"


def _visible(entry: MemoryMetadata, repo_id: str) -> bool:
    return entry.scope == "global" or entry.repo_id == repo_id


def _identity(entry: MemoryMetadata) -> tuple:
    return entry.scope, entry.repo_id, entry.key


def _revision(file_descriptor: int) -> str:
    stat = os.fstat(file_descriptor)
    return f"{stat.st_ino}:{stat.st_size}:{stat.st_mtime_ns}"


class MarkdownMemoryStore:
    def __init__(self, db: sqlite3.Connection | None, directory: Path):
        self._legacy_db = db
        self.directory = directory
        self.index_path = directory / _INDEX
        directory.mkdir(parents=True, exist_ok=True)
        with self._locked():
            if db is not None and not (directory / _MIGRATION).exists():
                self._import_sqlite(db)
            elif not self.index_path.exists():
                self._write(_INDEX, self._render_index())

    @contextmanager
    def _locked(self) -> Iterator[None]:
        with _file_lock(self.directory / ".memory.lock"):
            self._recover()
            yield

    def _write(self, filename: str, content: str | None) -> None:
        path = self.directory / filename
        if content is None:
            path.unlink(missing_ok=True)
            return
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=self.directory,
            prefix=".memory-", suffix=".tmp", delete=False,
        ) as handle:
            temp = Path(handle.name)
            try:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            except BaseException:
                handle.close()
                temp.unlink(missing_ok=True)
                raise
        try:
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

    def _recover(self) -> None:
        journal = self.directory / _JOURNAL
        if not journal.exists():
            return
        originals = json.loads(journal.read_text(encoding="utf-8"))
        if not isinstance(originals, dict):
            raise ValueError("Invalid Markdown memory transaction.")
        for filename, content in originals.items():
            if (filename not in {_INDEX, _MIGRATION}
                    and (not filename.endswith(".md")
                         or _record_filename(filename[:-3]) != filename)):
                raise ValueError("Invalid path in Markdown memory transaction.")
            if content is not None and not isinstance(content, str):
                raise ValueError("Invalid content in Markdown memory transaction.")
        for filename, content in originals.items():
            path = self.directory / filename
            if content is not None and not path.is_symlink() and path.exists():
                try:
                    if path.read_text(encoding="utf-8") == content:
                        continue
                except (OSError, UnicodeError):
                    pass
            self._write(filename, content)
        journal.unlink()

    def _commit(self, changes: dict[str, MemoryRecord | None], *, migrated: bool = False) -> None:
        documents = {_record_filename(key): _document(value) if value else None
                     for key, value in changes.items()}
        if migrated:
            documents[_MIGRATION] = "SQLite memories imported.\n"
        if not documents:
            return
        originals = {}
        for filename in [*documents, _INDEX]:
            path = self.directory / filename
            if path.is_symlink():
                raise ValueError("A Markdown memory path is a symlink.")
            originals[filename] = path.read_text(encoding="utf-8") if path.exists() else None
        self._write(_JOURNAL, json.dumps(originals, ensure_ascii=False))
        try:
            for filename, content in documents.items():
                self._write(filename, content)
            self._write(_INDEX, self._render_index())
            (self.directory / _JOURNAL).unlink()
        except BaseException:
            self._recover()
            raise

    def _read(self, memory_id: str, *, body: bool = False,
              expected_revision: str | None = None) -> MemoryCatalogEntry | MemoryRecord | None:
        try:
            path = self.directory / _record_filename(memory_id)
            if path.is_symlink():
                return None
            with path.open(encoding="utf-8") as handle:
                if expected_revision is not None and _revision(handle.fileno()) != expected_revision:
                    return None
                if handle.readline(4).strip() != "---":
                    return None
                metadata = {}
                for _ in range(len(MemoryMetadata.model_fields) + 1):
                    line = handle.readline(8192)
                    if line.strip() == "---":
                        break
                    key, separator, value = line.partition(": ")
                    if not separator or key in metadata:
                        return None
                    metadata[key] = json.loads(value)
                else:
                    return None
                if metadata.get("id") != memory_id:
                    return None
                if body:
                    content = handle.read(4096)
                    if expected_revision is not None and _revision(handle.fileno()) != expected_revision:
                        return None
                    return MemoryRecord.model_validate({**metadata, "content": content})
                return MemoryCatalogEntry.model_validate({**metadata, "revision": _revision(handle.fileno())})
        except (FileNotFoundError, UnicodeError, ValueError):
            return None

    def _entries(self) -> list[MemoryCatalogEntry]:
        entries = []
        for path in self.directory.glob("*.md"):
            if path.name == _INDEX:
                continue
            entry = self._read(path.stem)
            if isinstance(entry, MemoryCatalogEntry):
                entries.append(entry)
        entries.sort(key=lambda entry: entry.id)
        entries.sort(key=lambda entry: entry.updated_at, reverse=True)
        return entries

    def _render_index(self) -> str:
        lines = ["# Memory", ""]
        for entry in self._entries():
            if entry.status == "active":
                description = " ".join(entry.description.split())
                lines.append(f"- [{entry.id}]({_record_filename(entry.id)}) "
                             f"({entry.kind}) {description}")
        return "\n".join(lines) + "\n"

    def _import_sqlite(self, db: sqlite3.Connection) -> None:
        rows = db.execute(
            "SELECT id,scope,repo_id,kind,memory_key,description,content,source,"
            "source_session_id,status,created_at,updated_at FROM memories"
        ).fetchall()
        occupied = {(_identity(entry), entry.status) for entry in self._entries()}
        changes: dict[str, MemoryRecord | None] = {}
        for row in rows:
            record = MemoryStore._record(row)
            if (self.directory / _record_filename(record.id)).exists():
                continue
            if record.status != "superseded" and (_identity(record), record.status) in occupied:
                record = record.model_copy(update={"status": "superseded"})
            occupied.add((_identity(record), record.status))
            changes[record.id] = record
        self._commit(changes, migrated=True)

    def rebuild_index(self) -> int:
        """Recreate the human-readable catalog from the current memory files."""
        with self._locked():
            self._write(_INDEX, self._render_index())
            return sum(entry.status == "active" for entry in self._entries())

    def catalog(self, repo_id: str, *, limit: int = 500) -> list[MemoryCatalogEntry]:
        with self._locked():
            return [entry for entry in self._entries()
                    if entry.status == "active" and _visible(entry, repo_id)][:limit]

    def visible(self, repo_id: str, *, include_candidates: bool = False,
                limit: int = 500) -> list[MemoryRecord]:
        statuses = {"active", "candidate"} if include_candidates else {"active"}
        with self._locked():
            entries = [entry for entry in self._entries()
                       if entry.status in statuses and _visible(entry, repo_id)][:limit]
            return [record for entry in entries if (record := self._body(entry.id)) is not None]

    def _body(self, memory_id: str, *, expected_revision: str | None = None) -> MemoryRecord | None:
        record = self._read(memory_id, body=True, expected_revision=expected_revision)
        return record if isinstance(record, MemoryRecord) else None

    def _get_visible(self, memory_id: str, repo_id: str, *,
                     active_only: bool = False,
                     expected_revision: str | None = None) -> MemoryRecord | None:
        record = self._body(memory_id, expected_revision=expected_revision)
        if record and _visible(record, repo_id) and (not active_only or record.status == "active"):
            return record
        return None

    def get_visible(self, memory_id: str, repo_id: str, *, active_only: bool = False) -> MemoryRecord | None:
        with self._locked():
            return self._get_visible(memory_id, repo_id, active_only=active_only)

    def by_ids(self, ids: list[str], repo_id: str, *,
               revisions: dict[str, str] | None = None,
               limit: int | None = 10) -> list[MemoryRecord]:
        records = []
        with self._locked():
            for memory_id in dict.fromkeys(ids):
                if limit is not None and len(records) >= limit:
                    break
                revision = revisions.get(memory_id) if revisions is not None else None
                if revisions is not None and revision is None:
                    continue
                record = self._get_visible(memory_id, repo_id, active_only=True, expected_revision=revision)
                if record:
                    records.append(record)
        return records

    def _supersede(self, memory_id: str) -> MemoryRecord:
        record = self._body(memory_id)
        if record is None:
            raise ValueError("Memory changed or is unreadable.")
        return record.model_copy(update={"status": "superseded", "updated_at": now()})

    def _related_changes(self, entries: list[MemoryCatalogEntry], record: MemoryRecord,
                         ids: list[str] | tuple[str, ...]) -> dict[str, MemoryRecord | None]:
        if len(ids) != len(set(ids)) or len(ids) > 12:
            raise ValueError("Invalid consolidation ID set.")
        related = {entry.id for entry in entries
                   if entry.status == "active" and entry.scope == record.scope
                   and entry.repo_id == record.repo_id and entry.key != record.key}
        if not related.issuperset(ids):
            raise ValueError("Stale or out-of-scope consolidation decision.")
        return {memory_id: self._supersede(memory_id) for memory_id in ids}

    def add(self, *, scope: str, repo_id: str | None, kind: str, content: str,
            description: str | None = None, key: str | None = None,
            source: str = "explicit_user", source_session_id: str | None = None,
            status: str = "active",
            supersede_ids: list[str] | tuple[str, ...] = ()) -> MemoryRecord:
        content = check_memory_text(content)
        incoming = MemoryRecord(scope=scope, repo_id=repo_id, kind=kind,
                                key=normalized_key(key) if key else automatic_key(content),
                                description=description or content[:200], content=content,
                                source=source, source_session_id=source_session_id, status=status)
        with self._locked():
            entries = self._entries()
            same_key = [entry for entry in entries if _identity(entry) == _identity(incoming)]
            current = next((self._body(entry.id) for entry in same_key if entry.status == "active"), None)
            pending = next((self._body(entry.id) for entry in same_key if entry.status == "candidate"), None)
            changes: dict[str, MemoryRecord | None] = {}
            if incoming.status == "active":
                changes.update(self._related_changes(entries, incoming, supersede_ids))
                if pending:
                    changes[pending.id] = None
                if current and current.content == incoming.content:
                    self._commit(changes)
                    return current
                if current:
                    changes[current.id] = self._supersede(current.id)
            else:
                if current and current.content == incoming.content:
                    return current
                if pending and pending.content == incoming.content:
                    return pending
                if pending:
                    changes[pending.id] = None
            changes[incoming.id] = incoming
            self._commit(changes)
            return incoming

    def approve(self, memory_id: str, repo_id: str, *,
                supersede_ids: list[str] | tuple[str, ...] = ()) -> MemoryRecord:
        with self._locked():
            record = self._get_visible(memory_id, repo_id)
            if record is None or record.status != "candidate":
                raise ValueError("Unknown or non-candidate memory for this repository.")
            entries = self._entries()
            changes = self._related_changes(entries, record, supersede_ids)
            for entry in entries:
                if entry.status == "active" and _identity(entry) == _identity(record):
                    changes[entry.id] = self._supersede(entry.id)
            approved = record.model_copy(update={"status": "active", "updated_at": now()})
            changes[memory_id] = approved
            self._commit(changes)
            return approved

    def reject(self, memory_id: str, repo_id: str) -> None:
        with self._locked():
            record = self._get_visible(memory_id, repo_id)
            if record is None or record.status != "candidate":
                raise ValueError("Unknown or non-candidate memory for this repository.")
            self._commit({memory_id: None})

    def forget(self, memory_id: str, repo_id: str) -> int:
        with self._locked():
            record = self._get_visible(memory_id, repo_id)
            if record is None:
                raise ValueError("Unknown memory ID for this repository.")
            changes = {entry.id: None for entry in self._entries()
                       if _identity(entry) == _identity(record)}
            # An explicit forget also scrubs this key from the migration source.
            # Commit that deletion first. The Markdown record remains retryable
            # if the archive is unavailable or the subsequent file write fails.
            if self._legacy_db is not None:
                with self._legacy_db:
                    self._legacy_db.execute(
                        "DELETE FROM memories WHERE scope=? AND repo_id IS ? AND memory_key=?",
                        _identity(record),
                    )
            self._commit(changes)
            return len(changes)

