"""Guarded snapshots for direct worktree edits and loss-averse undo.

Only tracked PatchProposal edits are covered. Arbitrary Bash side effects are not.
SQLite stores original byte contents; all paths are revalidated by Policy on undo.
"""
from __future__ import annotations

import os
import stat
from pathlib import Path
from uuid import uuid4

from repopilot.core.models import PatchProposal
from repopilot.core.permissions import Policy
from repopilot.tools.edit_tools import check_originals, digest


class UndoConflict(PermissionError):
    """An external edit prevents automatic rollback of this checkpoint."""


def capture_originals(policy: Policy, patch: PatchProposal) -> list[dict]:
    """Verify original hashes and capture bytes before applying a patch."""
    check_originals(policy, patch)
    snapshots = []
    for change in patch.changes:
        path = policy.path(change.path)
        if path.exists() and not path.is_file():
            raise PermissionError(f"Not a regular file: {change.path}")
        before = path.read_bytes() if path.exists() else None
        actual = digest(before) if before is not None else None
        if actual != patch.before[change.path]:
            raise UndoConflict(f"File changed before applying patch: {change.path}")
        after = change.content.encode("utf-8") if change.content is not None else None
        snapshots.append({
            "path": change.path,
            "before": before,
            "before_mode": stat.S_IMODE(path.stat().st_mode) if before is not None else None,
            "after_sha256": digest(after) if after is not None else None,
        })
    return snapshots


def _read_current(path: Path) -> bytes | None:
    if path.exists() and not path.is_file():
        raise UndoConflict(f"Not a regular file: {path}")
    return path.read_bytes() if path.exists() else None


def restore_originals(policy: Policy, snapshots: list[dict]) -> list[str]:
    """Preflight ALL files, then restore original bytes, rolling back on I/O error.

    No force option: overwriting external edits is not permitted. The caller
    persists the undoing/undone state to protect against crash replays.
    """
    targets = []
    for item in snapshots:
        try:
            path = policy.path(item["path"])
            current = _read_current(path)
        except (PermissionError, OSError) as error:
            # Still in the read-only preflight phase, so retry is safe later.
            raise UndoConflict(f"Undo blocked: {item['path']} is no longer an accessible "
                               "regular file inside the workspace.") from error
        actual = digest(current) if current is not None else None
        if actual != item["after_sha256"]:
            raise UndoConflict(f"Undo blocked: {item['path']} has changed since RepoPilot's edit. "
                               "Back up or inspect the file; automatic undo will not overwrite it.")
        targets.append((path, item, current))

    # Stage all restored byte buffers before replacing any file.
    staged: list[tuple[Path, Path | None, dict, bytes | None]] = []
    replaced: list[tuple[Path, bytes | None, int | None]] = []
    try:
        for path, item, current in targets:
            raw = item["before"]
            tmp = None
            if raw is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(path.name + "." + uuid4().hex + ".undo.tmp")
                tmp.write_bytes(raw)
                if item["before_mode"] is not None:
                    os.chmod(tmp, item["before_mode"])
            staged.append((path, tmp, item, current))
        for path, tmp, item, current in staged:
            post_mode = stat.S_IMODE(path.stat().st_mode) if current is not None else None
            if tmp is None:
                path.unlink(missing_ok=True)
            else:
                os.replace(tmp, path)
            replaced.append((path, current, post_mode))
    except BaseException:
        # Rollback of this undo restores the after-edit bytes where possible.
        for path, after, post_mode in reversed(replaced):
            try:
                if after is None:
                    path.unlink(missing_ok=True)
                else:
                    rollback = path.with_name(path.name + "." + uuid4().hex + ".rollback.tmp")
                    try:
                        rollback.write_bytes(after)
                        if post_mode is not None:
                            os.chmod(rollback, post_mode)
                        os.replace(rollback, path)
                    finally:
                        rollback.unlink(missing_ok=True)
            except OSError:
                # Leave persistent 'undoing' for manual recovery: don't lie about success.
                pass
        raise
    finally:
        for _, tmp, _, _ in staged:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    return [item["path"] for _, item, _ in targets]
