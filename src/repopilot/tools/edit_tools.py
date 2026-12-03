from __future__ import annotations

import difflib
import hashlib
import json
import os
import stat
from pathlib import Path
from uuid import uuid4

from repopilot.core.models import FileChange, PatchProposal, PatchSpec
from repopilot.core.permissions import Policy


MAX_PATCH_FILE_BYTES = 1_000_000


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def patch_hash(patch: PatchProposal | dict) -> str:
    data = patch.model_dump() if isinstance(patch, PatchProposal) else dict(patch)
    data.pop("patch_id", None)
    data.pop("created_at", None)
    return digest(json.dumps(data, sort_keys=True, ensure_ascii=False,
                             separators=(",", ":")).encode("utf-8"))


def read_patch_source(target: Path) -> bytes | None:
    if not target.exists():
        return None
    if not target.is_file():
        raise ValueError("Can only patch regular files.")
    if target.stat().st_size > MAX_PATCH_FILE_BYTES:
        raise ValueError("Patch source file too large.")
    return target.read_bytes()


def proposal(policy: Policy, spec: PatchSpec, *,
             expected_before: dict[str, str | None] | None = None) -> PatchProposal:
    policy.check("proposal", "model")
    changes: list[FileChange] = []
    before: dict[str, str | None] = {}
    diffs = []
    for change in spec.changes:
        target = policy.path(change.path)
        name = target.relative_to(policy.root).as_posix()
        if any(existing.casefold() == name.casefold() for existing in before):
            raise ValueError("Duplicate or case-colliding paths in patch.")
        raw = read_patch_source(target)
        current = digest(raw) if raw is not None else None
        if expected_before is not None and (name not in expected_before or expected_before[name] != current):
            raise PermissionError(f"Worker candidate is stale: source changed at {name}.")
        old = raw.decode("utf-8") if raw is not None else ""
        new = change.content if change.content is not None else ""
        if len(new.encode("utf-8")) > MAX_PATCH_FILE_BYTES:
            raise ValueError("Patch replacement too large.")
        if (raw is None and change.content is None) or (raw is not None and old == new and change.content is not None):
            continue
        before[name] = current
        changes.append(FileChange(path=name, content=change.content))
        # The canonical full content is authoritative, not parsing arbitrary LLM diffs.
        lines = list(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                    fromfile=f"a/{name}" if raw is not None else "/dev/null",
                    tofile=f"b/{name}" if change.content is not None else "/dev/null"))
        diffs.append("".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
                             for line in lines))
    if not changes:
        raise ValueError("Patch has no changes.")
    if expected_before is not None and before != expected_before:
        raise PermissionError("Worker candidate is stale: the combined patch no longer matches the saved changes.")
    patch = PatchProposal(patch_id="", rationale=spec.rationale, changes=tuple(changes),
                          before=before, diff="".join(diffs))
    return patch.model_copy(update={"patch_id": patch_hash(patch)})


def verify_patch(patch: PatchProposal, expected: str) -> None:
    if expected != patch.patch_id or patch_hash(patch) != expected:
        raise PermissionError("Patch hash mismatch; inspect the current diff and approve its full hash.")


def check_originals(policy: Policy, patch: PatchProposal) -> None:
    for name, expected in patch.before.items():
        path = policy.path(name)
        actual = digest(path.read_bytes()) if path.is_file() else None
        if actual != expected:
            raise PermissionError(f"Source changed after proposal: {name}; generate a new patch.")


def manifest(policy: Policy) -> dict[str, str]:
    total = 0
    result = {}
    for path in policy.files():
        total += path.stat().st_size
        if total > 100_000_000:
            raise ValueError("Workspace exceeds 100 MB copy budget.")
        result[path.relative_to(policy.root).as_posix()] = digest(path.read_bytes())
    return result


def write_changes(policy: Policy, patch: PatchProposal) -> None:
    # Validate every target before any write; rollback if a filesystem write fails.
    targets = [(policy.path(c.path), c.content) for c in patch.changes]
    originals = {p: p.read_bytes() if p.exists() else None for p, _ in targets}
    staged: list[tuple[Path, Path | None, str | None]] = []
    try:
        for path, content in targets:
            if content is None:
                staged.append((path, None, None))
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            # A full target basename plus a 32-character UUID can push a
            # verified-copy workspace over the classic Windows MAX_PATH limit.
            # Keep the staged file a short sibling so os.replace stays atomic.
            temp = path.with_name(f".rp-{uuid4().hex[:12]}.tmp")
            created = False
            try:
                # Exclusive creation preserves normal new-file permissions
                # and never overwrites an unrelated file on a name collision.
                with temp.open("xb") as handle:
                    created = True
                    handle.write(content.encode("utf-8"))
                if path.exists():
                    os.chmod(temp, stat.S_IMODE(path.stat().st_mode))
            except BaseException:
                if created:
                    temp.unlink(missing_ok=True)
                raise
            staged.append((path, temp, content))
        for path, temp, content in staged:
            if content is None:
                path.unlink(missing_ok=True)
            else:
                os.replace(temp, path)
    except BaseException:
        for path, raw in originals.items():
            if raw is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(raw)
        raise
    finally:
        for _, temp, _ in staged:
            if temp is not None:
                temp.unlink(missing_ok=True)


def create_copy(policy: Policy, destination: Path) -> dict[str, str]:
    if destination.exists():
        raise ValueError("Workspace already exists; inspect saved state instead of reapplying.")
    snapshot = manifest(policy)
    destination.mkdir(parents=True)
    for name, expected in snapshot.items():
        raw = policy.path(name).read_bytes()
        if digest(raw) != expected:
            raise PermissionError("Repository changed while copying.")
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return snapshot
