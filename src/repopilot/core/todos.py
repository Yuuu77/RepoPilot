"""Persisted TodoWrite + S10-inspired task identity and dependency checks.

A model-authored plan is not proof of execution. IDs and owners are issued by
the harness. Requests are validated transactionally before replacing task state.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

from repopilot.core.models import ReadProgress, TodoItem

_READ_WORDS = re.compile(r"(?:读取|读完|阅读|\bread\b)", re.IGNORECASE)
_PY_FILE = re.compile(
    r"(?<![A-Za-z0-9_.-])((?:[A-Za-z0-9_.-]+[/\\])*[A-Za-z0-9_.-]+\.py)\b",
    re.IGNORECASE,
)


def merge_ranges(ranges: list[list[int]]) -> list[list[int]]:
    """Return a sorted, non-overlapping union of inclusive line intervals."""
    result: list[list[int]] = []
    for lo, hi in sorted((int(lo), int(hi)) for lo, hi in ranges if lo <= hi):
        if result and lo <= result[-1][1] + 1:
            result[-1][1] = max(result[-1][1], hi)
        else:
            result.append([lo, hi])
    return result


def record_read(progress: dict[str, ReadProgress], path: str, fingerprint: str,
                total_lines: int, start: int, end: int) -> dict:
    """Update only after a successful read; reset ranges on content changes."""
    old = progress.get(path)
    if old is None or old.content_sha256 != fingerprint:
        old = ReadProgress(content_sha256=fingerprint, total_lines=total_lines)
    previous = old.ranges
    overlap = sum(max(0, min(end, hi) - max(start, lo) + 1) for lo, hi in previous)
    old.total_lines = total_lines
    if start <= end:
        old.ranges = merge_ranges(previous + [[start, end]])
    progress[path] = old
    return {
        "already_read_lines": overlap,
        "already_read": start <= end and overlap == end - start + 1,
        "verified_complete": is_complete(old),
    }


def is_complete(progress: ReadProgress) -> bool:
    """A recorded empty file is complete; others must cover 1..EOF."""
    return progress.total_lines == 0 or progress.ranges == [[1, progress.total_lines]]


def _read_file_paths(content: str) -> list[str]:
    if not _READ_WORDS.search(content):
        return []
    return [match.replace("\\", "/") for match in _PY_FILE.findall(content)]


def _verify_read_evidence(item: TodoItem, progress: dict[str, ReadProgress]) -> None:
    if item.status != "completed":
        return
    for path in _read_file_paths(item.content):
        # Full relative paths are preferred. A basename is accepted only if unique.
        candidates = [
            value for name, value in progress.items()
            if name.casefold() == path.casefold()
            or ("/" not in path and name.rsplit("/", 1)[-1].casefold() == path.casefold())
        ]
        if len(candidates) != 1 or not is_complete(candidates[0]):
            raise ValueError(
                f"Cannot mark reading {path} completed without verified read_file "
                "coverage from line 1 through EOF. Keep the step in_progress."
            )


def validate_todos(todos: list[TodoItem], progress: dict[str, ReadProgress]) -> None:
    """Validate the entire candidate DAG and evidence without changing state."""
    if len(todos) > 20:
        raise ValueError("TodoWrite accepts at most 20 steps.")
    if sum(item.status == "in_progress" for item in todos) > 1:
        raise ValueError("Only one todo can be in_progress in single-agent mode.")
    ids = [item.id for item in todos]
    if any(not identifier for identifier in ids) or len(ids) != len(set(ids)):
        raise ValueError("Todos require unique, non-empty IDs.")
    contents = [item.content.strip().casefold() for item in todos]
    if any(not content for content in contents):
        raise ValueError("Todo content must not be blank.")
    if len(set(contents)) != len(contents):
        raise ValueError("Todo steps must have unique content.")
    lookup = {item.id: item for item in todos}
    for item in todos:
        if len(item.blocked_by) != len(set(item.blocked_by)):
            raise ValueError(f"Duplicate dependencies on todo {item.id}.")
        if item.id in item.blocked_by:
            raise ValueError(f"Todo {item.id} cannot depend on itself.")
        for predecessor in item.blocked_by:
            if predecessor not in lookup:
                raise ValueError(f"Unknown dependency {predecessor} on todo {item.id}.")
            if item.status in {"in_progress", "completed"} and lookup[predecessor].status != "completed":
                raise ValueError(f"Todo {item.id} is blocked by unfinished dependency {predecessor}.")
        _verify_read_evidence(item, progress)

    # DFS detects indirect cycles; dependencies must form a DAG even when pending.
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(identifier: str) -> None:
        if identifier in visiting:
            raise ValueError("Todo dependencies contain a cycle.")
        if identifier in visited:
            return
        visiting.add(identifier)
        for dep in lookup[identifier].blocked_by:
            visit(dep)
        visiting.remove(identifier)
        visited.add(identifier)

    for identifier in ids:
        visit(identifier)


def apply_todo_write(
    current: list[TodoItem],
    requested: Sequence[object],
    progress: dict[str, ReadProgress],
    *,
    actor: str = "Coding",
) -> list[TodoItem]:
    """S05-compatible snapshot update that cannot silently erase S10 tasks.

    Inputs accept optional ``id`` for existing tasks. Legacy model calls that
    omit IDs are matched by exact normalized content. New IDs are always
    generated by the harness. No partial mutation happens on failure.
    """
    if len(requested) > 20:
        raise ValueError("TodoWrite accepts at most 20 steps.")
    current_ids = {item.id: item for item in current}
    current_content = {item.content.strip().casefold(): item for item in current}
    proposed: list[TodoItem] = []
    used: set[str] = set()
    for draft in requested:
        explicit_id = getattr(draft, "id", None)
        content = draft.content.strip()
        if explicit_id is not None:
            old = current_ids.get(explicit_id)
            if old is None:
                raise ValueError("Unknown Todo ID. Omit id when creating a new Todo.")
        else:
            old = current_content.get(content.casefold())

        if old is None:
            if draft.status == "completed":
                raise ValueError("A new Todo must be pending or in_progress before completion.")
            item = TodoItem(content=content, status=draft.status)
            if draft.status == "in_progress":
                item.owner = actor
            if getattr(draft, "blocked_by", None) is not None:
                item.blocked_by = list(draft.blocked_by)
        else:
            if old.id in used:
                raise ValueError("Same Todo cannot appear twice in one update.")
            if content.casefold() != old.content.strip().casefold():
                raise ValueError("Todo content is immutable; create a new Todo instead.")
            legal = {
                "pending": {"pending", "in_progress"},
                "in_progress": {"in_progress", "completed"},
                "completed": {"completed"},
            }
            if draft.status not in legal[old.status]:
                raise ValueError(
                    f"Illegal Todo transition {old.status} -> {draft.status} for {old.id}. "
                    "Use in_progress before completed."
                )
            item = old.model_copy(deep=True)
            item.status = draft.status
            if getattr(draft, "blocked_by", None) is not None:
                proposed_deps = list(draft.blocked_by)
                if not set(old.blocked_by).issubset(proposed_deps):
                    raise ValueError("Cannot silently remove existing Todo dependencies.")
                if (old.status != "pending" or old.owner is not None) and proposed_deps != old.blocked_by:
                    raise ValueError("Dependencies cannot change after claiming a Todo.")
                item.blocked_by = proposed_deps
            if draft.status == "in_progress" and old.status == "pending":
                item.owner = actor
            if draft.status == "completed" and old.status != "completed":
                if item.owner not in (None, actor):
                    raise ValueError(f"Todo {item.id} belongs to {item.owner}, not {actor}.")
                item.owner = actor  # migrate a historical in_progress Todo without owner
        if item.id in used:
            raise ValueError("Duplicate Todo ID in update.")
        used.add(item.id)
        proposed.append(item)

    missing = [old.id for old in current if old.id not in used]
    if missing:
        raise ValueError(
            "Cannot silently remove or replace Todo steps: " + ", ".join(missing) +
            ". Continue existing tasks or start a new user task."
        )
    validate_todos(proposed, progress)
    return proposed


def create_simple_plan(
    current: list[TodoItem],
    steps: Sequence[str],
    progress: dict[str, ReadProgress],
    *,
    actor: str = "Coding",
) -> list[TodoItem]:
    """Create an ID-free sequential plan without weakening the S10 task ledger.

    For a new user request, Runtime creates a new TaskState. Repeating the
    *same* plan within that task is a no-op; a different plan cannot silently
    discard unfinished work. Task IDs/owners/dependency IDs remain runtime-owned.
    """
    if not 1 <= len(steps) <= 20:
        raise ValueError("Provide between 1 and 20 Todo steps.")
    cleaned = [step.strip() for step in steps]
    if any(not step or len(step) > 300 for step in cleaned):
        raise ValueError("Todo steps must be nonempty and at most 300 characters.")
    if len({step.casefold() for step in cleaned}) != len(cleaned):
        raise ValueError("Todo steps must have unique content.")
    if current:
        if [item.content.casefold() for item in current] == [step.casefold() for step in cleaned]:
            # Models may re-submit the same plan after an interruption. Never
            # rewind completed steps or change stable IDs/dependencies.
            return [item.model_copy(deep=True) for item in current]
        raise ValueError(
            "An existing Todo plan is already persisted. Do not replace or "
            "erase it within the same task. Continue it with todo_advance, "
            "or use todo_update for advanced dependency management."
        )
    proposed: list[TodoItem] = []
    for index, content in enumerate(cleaned):
        item = TodoItem(content=content,
                        status="in_progress" if index == 0 else "pending",
                        owner=actor if index == 0 else None,
                        blocked_by=[proposed[-1].id] if index else [])
        proposed.append(item)
    validate_todos(proposed, progress)
    return proposed


def advance_todo(
    current: list[TodoItem],
    progress: dict[str, ReadProgress],
    *,
    actor: str = "Coding",
    expected_step: int | None = None,
) -> list[TodoItem]:
    """Complete the current step and atomically claim the next ready step.

    Operates on a deep copy and commits only after the original evidence,
    owner, dependency and single-in-progress checks pass. The optional
    1-based expected_step prevents stale/repeated model calls from advancing
    another step by accident. No model-supplied UUID is required.
    """
    if not current:
        raise ValueError("No Todo plan exists. Call todo_write with steps first.")
    proposed = [item.model_copy(deep=True) for item in current]
    active = [i for i, item in enumerate(proposed) if item.status == "in_progress"]
    if len(active) > 1:
        raise ValueError("Only one todo can be in_progress in single-agent mode.")
    if active:
        index = active[0]
        item = proposed[index]
        if expected_step is not None and expected_step != index + 1:
            raise ValueError(
                f"Stale Todo advance: expected T{expected_step}, "
                f"but current step is T{index + 1}. Inspect the plan before retrying."
            )
        if item.owner not in (actor, None):
            raise ValueError(f"Todo T{index + 1} belongs to {item.owner}, not {actor}.")
        item.status = "completed"
        item.owner = actor
    else:
        # Useful for old S10/SQLite plans that have no claimed task yet.
        # Already-completed plans are harmless to inspect but are not rewound.
        if all(item.status == "completed" for item in proposed):
            return proposed

    lookup = {item.id: item for item in proposed}
    ready = [i for i, item in enumerate(proposed) if item.status == "pending" and
             all(lookup[dep].status == "completed" for dep in item.blocked_by)]
    if not active and expected_step is not None and ready and expected_step != ready[0] + 1:
        raise ValueError(
            f"Stale Todo advance: expected T{expected_step}, "
            f"but next ready step is T{ready[0] + 1}."
        )
    if ready:
        item = proposed[ready[0]]
        item.status = "in_progress"
        item.owner = actor
    validate_todos(proposed, progress)
    return proposed


def update_todo(
    current: list[TodoItem],
    progress: dict[str, ReadProgress],
    task_id: str,
    action: str,
    *,
    actor: str = "Coding",
    add_blocked_by: Sequence[str] = (),
) -> list[TodoItem]:
    """S10-style atomic operation on a single task, never a list replacement."""
    proposed = [item.model_copy(deep=True) for item in current]
    lookup = {item.id: item for item in proposed}
    task = lookup.get(task_id)
    if task is None:
        raise ValueError(f"Unknown Todo ID: {task_id}")
    if action == "add_dependencies":
        if task.status != "pending" or task.owner is not None:
            raise ValueError("Add dependencies only to an unclaimed pending Todo.")
        if not add_blocked_by:
            raise ValueError("Provide at least one dependency ID.")
        task.blocked_by = list(dict.fromkeys(task.blocked_by + list(add_blocked_by)))
    elif action == "claim":
        if add_blocked_by:
            raise ValueError("Dependencies cannot be changed while claiming a Todo.")
        if task.status != "pending":
            raise ValueError(f"Todo {task_id} is {task.status}, cannot claim.")
        task.status = "in_progress"
        task.owner = actor
    elif action == "complete":
        if add_blocked_by:
            raise ValueError("Dependencies cannot be changed while completing a Todo.")
        if task.status != "in_progress":
            raise ValueError(f"Todo {task_id} is {task.status}, cannot complete.")
        if task.owner not in (actor, None):
            raise ValueError(f"Todo {task_id} belongs to {task.owner}, not {actor}.")
        task.status = "completed"
        task.owner = actor
    else:
        raise ValueError(f"Unsupported Todo action: {action}")
    validate_todos(proposed, progress)
    return proposed


def render_todos(todos: list[TodoItem]) -> str:
    markers = {"pending": "[ ]", "in_progress": "[>]", "completed": "[x]"}
    return "\n".join(
        f"{markers[item.status]} {item.content} (id={item.id}"
        + (f", owner={item.owner}" if item.owner else "")
        + (f", blockedBy={item.blocked_by}" if item.blocked_by else "")
        + ")" for item in todos
    ) or "(no todo steps)"


def render_todo_brief(todos: list[TodoItem]) -> str:
    """Human/LLM readable plan without repeated full UUIDs or JSON fields."""
    markers = {"pending": "[ ]", "in_progress": "[>]", "completed": "[x]"}
    references = {item.id: f"T{i + 1}" for i, item in enumerate(todos)}
    lines: list[str] = []
    for index, item in enumerate(todos, 1):
        dependencies = ",".join(references.get(dep, "unknown") for dep in item.blocked_by)
        owner = f" owner={item.owner}" if item.owner and item.owner != "Coding" else ""
        suffix = f" blockedBy={dependencies}" if dependencies else ""
        lines.append(f"T{index} {markers[item.status]} {item.content}{suffix}{owner}")
    return "\n".join(lines) or "(no todo steps)"
