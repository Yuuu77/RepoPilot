"""Small, recoverable four-stage context compaction for OpenAI tool messages."""
from __future__ import annotations

import json
import os
import re
import secrets
from pathlib import Path
from typing import Awaitable, Callable

from repopilot.core.models import Session

_ARCHIVE_PATTERN = re.compile(r"\[Archived tool output: (out_[0-9a-f]{32})\]")


class ToolOutputArchive:
    """Session-scoped immutable UTF-8 archives. IDs never become filesystem paths."""

    def __init__(self, state_dir: Path, session_id: str):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", session_id):
            raise ValueError("Invalid session ID")
        self.directory = state_dir / "tool_outputs" / session_id

    def save(self, content: str) -> str:
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        for _ in range(4):
            output_id = "out_" + secrets.token_hex(16)
            path = self.directory / (output_id + ".txt")
            try:
                with path.open("x", encoding="utf-8") as file:
                    os.chmod(path, 0o600)
                    file.write(content)
                return output_id
            except FileExistsError:
                continue
        raise RuntimeError("Could not allocate tool output ID")

    def read(self, output_id: str, start: int = 0, limit: int = 4000) -> dict:
        if not re.fullmatch(r"out_[0-9a-f]{32}", output_id):
            raise ValueError("Invalid output ID")
        if start < 0 or not 1 <= limit <= 8000:
            raise ValueError("Invalid output range")
        path = self.directory / (output_id + ".txt")
        if path.is_symlink():
            raise ValueError("Archived output is not a regular file")
        try:
            with path.open("r", encoding="utf-8") as handle:
                # Character offsets, not byte offsets, so Unicode ranges stay stable.
                data = handle.read()
        except FileNotFoundError as error:
            raise ValueError(
                "Archived output not found in this session. Use only an output_id "
                "shown in a tool result, or repeat the original read/search."
            ) from error
        return {"output_id": output_id, "start": start, "end": min(start + limit, len(data)),
                "total_chars": len(data), "content": data[start:start + limit]}

    def archive_message(self, text: str, preview_chars: int = 0) -> str:
        if _ARCHIVE_PATTERN.search(text):
            return text
        output_id = self.save(text)
        preview = text[:preview_chars] if preview_chars else ""
        return (f"[Archived tool output: {output_id}] Original size: {len(text)} chars. "
                "Use read_tool_output to read a range.\n" + preview)


def repair_tool_pairs(messages: list[dict]) -> None:
    """Finish interrupted batches with errors; never replay side effects on resume."""
    answered = {m.get("tool_call_id") for m in messages if m.get("role") == "tool"}
    for message in list(messages):
        for call in message.get("tool_calls", []):
            if call["id"] not in answered:
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": '{"success":false,"error":"Interrupted; inspect state before retry."}'})


def estimated_chars(messages: list[dict], system: str = "", tools: list[dict] | None = None) -> int:
    return len(json.dumps(messages, ensure_ascii=False)) + len(system) + len(json.dumps(tools or [], ensure_ascii=False))


def request_context_parts(messages: list[dict], *, notes: list[dict] | None = None,
                          system: str = "", tools: list[dict] | None = None) -> dict[str, int]:
    """Break down the SAME character estimate used for the final model request.

    `notes` are prepended to ordinary messages. Computing the difference of
    the combined JSON length includes array separators exactly once. This is
    an approximate *character* budget, never a provider token count.
    """
    notes = notes or []
    messages_chars = len(json.dumps(messages, ensure_ascii=False))
    notes_chars = len(json.dumps(notes + messages, ensure_ascii=False)) - messages_chars
    system_chars = len(system)
    tools_chars = len(json.dumps(tools or [], ensure_ascii=False))
    return {"messages": messages_chars, "notes": notes_chars, "system": system_chars,
            "tools": tools_chars, "total": messages_chars + notes_chars + system_chars + tools_chars}


def _completed_groups(messages: list[dict]) -> list[tuple[int, int]]:
    """Return valid completed, indivisible OpenAI assistant/tool result groups."""
    groups = []
    i = 0
    while i < len(messages):
        start = i
        msg = messages[i]
        calls = msg.get("tool_calls", []) if msg.get("role") == "assistant" else []
        if calls:
            ids = [c.get("id") for c in calls]
            j = i + 1
            seen = []
            while j < len(messages) and messages[j].get("role") == "tool":
                seen.append(messages[j].get("tool_call_id"))
                j += 1
            if not ids or set(ids) != set(seen) or len(ids) != len(seen):
                # Never snip an incomplete tool batch (including a pending approval).
                break
            groups.append((start, j))
            i = j
        elif msg.get("role") == "tool":
            break
        else:
            groups.append((i, i + 1))
            i += 1
    return groups


def micro_compact(messages: list[dict], archive: ToolOutputArchive, keep_recent: int = 3,
                  target: int = 0, system: str = "", tools: list[dict] | None = None,
                  estimate: Callable[[list[dict]], int] | None = None) -> int:
    """First replace consumed results; if the latest unseen batch is too big, fit it too."""
    groups = _completed_groups(messages)
    safe_end = groups[-1][1] if groups else 0
    positions = [i for i in range(safe_end) if messages[i].get("role") == "tool"]
    last_group = groups[-1] if groups else (0, 0)
    unseen = set(range(*last_group)) if (last_group[1] == len(messages)
                 and messages[last_group[0]].get("tool_calls")) else set()
    consumed = [i for i in positions if i not in unseen]
    to_consider = consumed[:-keep_recent] if keep_recent else consumed
    changed = 0
    # An Agent Loop can inject summary, Memory and Todo messages which are
    # not part of session.messages. Use its complete-request accounting when
    # supplied, not a partial estimate based on the stored messages alone.
    measure = estimate or (lambda value: estimated_chars(value, system, tools))

    def replace(i: int, preview: int = 0) -> None:
        nonlocal changed
        content = messages[i].get("content", "")
        if not isinstance(content, str) or len(content) <= 120 or _ARCHIVE_PATTERN.search(content):
            return
        messages[i]["content"] = archive.archive_message(content, preview)
        changed += 1

    for pos in to_consider:
        if target and measure(messages) <= target:
            break
        replace(pos)

    # A single parallel batch can overflow even when none of its results have been
    # consumed. Archive the largest unseen results with previews instead of dropping them.
    if target and measure(messages) > target:
        remaining = [i for i in positions if i in unseen]
        for pos in sorted(remaining, key=lambda i: len(str(messages[i].get("content", ""))), reverse=True):
            if measure(messages) <= target:
                break
            replace(pos, preview=300)
    return changed


def _persist_transcript(state_dir: Path, session: Session, messages: list[dict]) -> str:
    directory = state_dir / "transcripts" / session.session_id
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    name = "transcript_" + secrets.token_hex(16) + ".json"
    path = directory / name
    with path.open("x", encoding="utf-8") as file:
        os.chmod(path, 0o600)
        json.dump(messages, file, ensure_ascii=False)
    return name


def _summary_input(messages: list[dict], existing: str, goal: str, max_chars: int = 16000) -> str:
    """Bound LLM input; archived chunks are still recoverable from the transcript."""
    parts = ["Current goal: " + goal[:1500], "Prior summary: " + existing[-3000:]]
    remaining = max(0, max_chars - sum(map(len, parts)) - 300)
    per_message = 850
    for message in messages:
        if remaining <= 0:
            break
        content = str(message.get("content") or "")
        if message.get("tool_calls"):
            content += " Tools: " + ", ".join(c.get("function", {}).get("name", "unknown") for c in message["tool_calls"])
        part = f'{message.get("role")}: {content[:per_message]}\n'
        if len(part) > remaining:
            part = part[:remaining]
        parts.append(part)
        remaining -= len(part)
    return "\n".join(parts)


async def layered_compact(session: Session, state_dir: Path, *, limit: int,
                          soft_limit: int, keep_recent: int, summary_enabled: bool,
                          summary_max_chars: int, system: str, tools: list[dict],
                          summarize: Callable[[str], Awaitable[str]] | None,
                          force: bool = False,
                          request_context: Callable[[], tuple[list[dict], str]] | None = None) -> dict:
    """Compact using the same *complete* request estimate as the Agent Loop.

    `request_context` supplies current injected notes and the full system
    preamble. Call it again after an LLM summary, because the new summary is
    re-injected into the NEXT model request. Old direct callers remain valid.
    """
    def measure(candidate: list[dict]) -> int:
        notes, active_system = request_context() if request_context else ([], system)
        return request_context_parts(candidate, notes=notes, system=active_system,
                                     tools=tools)["total"]

    before = measure(session.messages)
    if before <= soft_limit and not force:
        return {"before": before, "after": before, "micro": 0, "snipped": 0, "summarized": False}
    messages = json.loads(json.dumps(session.messages, ensure_ascii=False))
    archive = ToolOutputArchive(state_dir, session.session_id)
    target = min(soft_limit, int(limit * .75))
    micro = micro_compact(messages, archive, keep_recent, target, system, tools,
                          estimate=measure)
    after = measure(messages)
    snipped = 0
    summarized = False
    if after > target or (force and after > 1000):
        groups = _completed_groups(messages)
        # Keep the current user instruction and recent tool batches. Never cut inside a batch.
        current_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
        candidates = [g for g in groups if g[1] <= max(0, len(messages)-6)
                      and g[0] != current_user]
        if candidates:
            # Keep at least three latest completed groups; preserve current user separately.
            keep_starts = {g[0] for g in groups[-3:]}
            candidates = [g for g in candidates if g[0] not in keep_starts]
        if candidates:
            cutoff = candidates[-1][1]
            # Only remove a contiguous prefix, or after the current user within one turn.
            keep_user = current_user >= 0 and current_user < cutoff
            removed = [m for i, m in enumerate(messages[:cutoff]) if not (keep_user and i == current_user)]
            if removed:
                # Persist the full original messages before editing the active context.
                transcript = _persist_transcript(state_dir, session, messages)
                new_summary = session.summary
                if summary_enabled and summarize:
                    prompt = _summary_input(removed, session.summary, session.task.goal)
                    # Fail closed: the caller retains the original session if summary fails.
                    summarized_text = (await summarize(prompt)).strip()
                    if not summarized_text:
                        raise ValueError("LLM returned an empty context summary")
                    new_summary = summarized_text[:summary_max_chars]
                    summarized = True
                elif summary_enabled:
                    # No summarizer available: do not irreversibly drop semantic history.
                    session.messages = messages  # Safe deterministic micro compaction only.
                    return {"before": before, "after": after, "micro": micro,
                            "snipped": 0, "summarized": False, "pending_summary": True}
                # Summary in system is authoritative only as context, not task state.
                kept = [messages[current_user]] if keep_user else []
                kept += [{"role": "assistant", "content": f"[Earlier context archived: {transcript}]. "
                          "Previous tool calls are complete; do not rerun them automatically."}]
                kept += messages[cutoff:]
                session.summary = new_summary
                messages = kept
                snipped = len(removed)
    # The new summary may enlarge injected Notes even as old messages shrink.
    # Check against the *current* summary and run deterministic micro-compaction
    # once more on the remaining messages before handing control back.
    if measure(messages) > target:
        micro += micro_compact(messages, archive, keep_recent, target, system, tools,
                               estimate=measure)
    session.messages = messages
    return {"before": before, "after": measure(messages),
            "micro": micro, "snipped": snipped, "summarized": summarized}


def compact(session: Session, keep_turns: int = 4) -> None:
    """Legacy compatibility for existing callers; runtime uses layered_compact."""
    boundaries = [i for i, m in enumerate(session.messages) if m["role"] == "user"]
    cut = boundaries[-keep_turns] if len(boundaries) > keep_turns else 0
    if cut:
        old = session.messages[:cut]
        session.summary = (session.summary + "\n" + "\n".join(str(m.get("content", ""))[:200]
                           for m in old if m.get("role") == "user"))[-10000:]
        session.messages = session.messages[cut:]


def task_context(session: Session) -> str:
    task = session.task
    state = {"goal": task.goal, "status": task.status, "stage": task.stage,
             "permission": session.permission, "approved_hash": task.approved_hash,
             "todo_count": len(task.todos),
             "ready_todo_ids": [
                 todo.id for todo in task.todos if todo.status == "pending"
                 and all(any(dep.id == predecessor and dep.status == "completed"
                             for dep in task.todos) for predecessor in todo.blocked_by)
             ],
             "verified_read_progress": {
                 path: {"total_lines": info.total_lines, "ranges": info.ranges,
                        "verified_complete": info.total_lines == 0 or info.ranges == [[1, info.total_lines]]}
                 for path, info in list(task.read_progress.items())[:80]
             },
             "shell_requests": [{"request_id": r.request_id, "state": r.state, "reasons": r.reasons}
                                for r in session.shell_requests.values() if r.state in {"pending", "running"}],
             "patch_id": task.patch.patch_id if task.patch else None,
             "test": {"success": task.test.success, "exit_code": task.test.exit_code,
                      "stdout": task.test.stdout[-1500:], "stderr": task.test.stderr[-1500:]}
                      if task.test else None}
    if task.worker_batches:
        unresolved = task.unresolved_workers()
        state["workers"] = {
            "batch_count": len(task.worker_batches),
            "unresolved_required_count": len(unresolved),
            "unresolved_required_ids": [worker.worker_id for worker in unresolved[:8]],
            "results_tool": "read_worker_result",
        }
    return json.dumps(state, ensure_ascii=False)
