"""Human-facing adaptive Diff display; stored PatchProposal is never truncated."""
from __future__ import annotations

from dataclasses import dataclass

from rich.console import Console
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from repopilot.core.models import PatchProposal


@dataclass(frozen=True)
class DiffFile:
    path: str
    kind: str
    added: int
    removed: int
    text: str


def file_diffs(patch: PatchProposal) -> list[DiffFile]:
    lines = patch.diff.splitlines(keepends=True)
    sections: list[list[str]] = []
    current: list[str] = []
    for index, line in enumerate(lines):
        if (line.startswith("--- ") and index + 1 < len(lines)
                and lines[index + 1].startswith("+++ ")):
            if current:
                sections.append(current)
            current = [line]
        else:
            current.append(line)
    if current:
        sections.append(current)
    if len(sections) != len(patch.changes):
        # Do not invent statistics for an unexpected Diff format.
        raise ValueError("Cannot reconcile patch files with Unified Diff sections.")
    files = []
    for change, section in zip(patch.changes, sections):
        additions = sum(line.startswith("+") and not line.startswith("+++") for line in section)
        removals = sum(line.startswith("-") and not line.startswith("---") for line in section)
        kind = "create" if patch.before[change.path] is None else (
            "delete" if change.content is None else "modify")
        files.append(DiffFile(change.path, kind, additions, removals, "".join(section)))
    return files


def _safe(text: str) -> str:
    """Strip control/escape bytes from untrusted repository text before printing."""
    return "".join(c for c in text if c in "\n\t" or ord(c) >= 32 and ord(c) != 127)


def render_diff(console: Console, patch: PatchProposal, mode: str = "auto",
                path: str | None = None) -> None:
    """Show only a change summary by default; full diff is always explicit.

    The complete PatchProposal is kept intact for approvals and undo.
    """
    if mode not in {"auto", "stat", "full"}:
        raise ValueError("Unknown Diff display mode.")

    files = file_diffs(patch)
    selected = files
    if path is not None:
        selected = [item for item in files if item.path == path.replace("\\", "/")]
        if not selected:
            raise ValueError("Path is not part of the proposed patch. Use /diff --stat.")

    total_added = sum(item.added for item in files)
    total_removed = sum(item.removed for item in files)

    if path is None:
        if len(files) == 1:
            # Don't repeat a one-file summary in a table.
            item = files[0]
            verb = {"create": "Created", "modify": "Modified", "delete": "Deleted"}[item.kind]
            console.print(Text(
                f"{verb} {_safe(item.path)}  +{item.added}  -{item.removed} "
                f"| patch {patch.patch_id[:12]}", style="cyan"))
        else:
            console.print(Text(
                f"Proposed changes: {len(files)} files (+{total_added}, -{total_removed}) "
                f"| patch {patch.patch_id[:12]}", style="cyan"))
            table = Table(show_header=True, header_style="bold", box=None, padding=(0, 1))
            table.add_column("File", overflow="fold")
            table.add_column("Change", no_wrap=True)
            table.add_column("+", justify="right", style="green")
            table.add_column("-", justify="right", style="red")
            for item in files:
                table.add_row(_safe(item.path), item.kind, str(item.added), str(item.removed))
            console.print(table)

    # Both default event rendering and plain /diff are summary-only,
    # regardless of patch size. Manual full/file requests display details.
    if path is None and mode in {"auto", "stat"}:
        return

    for item in selected:
        visible = _safe(item.text)
        if console.is_terminal:
            with console.pager(styles=True):
                console.print(Syntax(visible, "diff", word_wrap=True))
        else:
            console.print(Syntax(visible, "diff", word_wrap=True))
