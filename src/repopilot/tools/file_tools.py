from __future__ import annotations

import asyncio
import hashlib
from typing import TYPE_CHECKING, Literal, Callable

from pydantic import Field, model_validator

from repopilot.core.models import PatchSpec, FileChange, StrictModel, ReadProgress
from repopilot.core.tool_registry import Tool
from repopilot.core.todos import (record_read, render_todos, apply_todo_write,
                                  render_todo_brief, create_simple_plan, advance_todo,
                                  update_todo)
from repopilot.tools.test_tools import run_process
from repopilot.tools.shell_tools import install_bash_tool

if TYPE_CHECKING:
    from repopilot.core.runtime import Runtime


class Empty(StrictModel):
    pass


class ListInput(StrictModel):
    prefix: str = "."
    limit: int = Field(default=200, ge=1, le=1000)


class ReadInput(StrictModel):
    path: str
    start_line: int = Field(default=1, ge=1)
    end_line: int | None = Field(default=None, ge=1)


class SearchInput(StrictModel):
    query: str = Field(min_length=1, max_length=1000)
    limit: int = Field(default=50, ge=1, le=200)


class WriteInput(StrictModel):
    path: str
    content: str
    rationale: str


class EditInput(StrictModel):
    path: str
    old_text: str = Field(min_length=1)
    new_text: str
    rationale: str


class DeleteInput(StrictModel):
    path: str
    rationale: str


class ReadToolOutputInput(StrictModel):
    output_id: str
    start: int = Field(default=0, ge=0)
    limit: int = Field(default=4000, ge=1, le=8000)


class TodoStepInput(StrictModel):
    # Model-facing todo_write never accepts user-invented IDs. Existing steps
    # are matched by content in the legacy S10-compatible snapshot form.
    content: str = Field(min_length=1, max_length=300)
    status: Literal["pending", "in_progress", "completed"] = "pending"
    blocked_by: list[str] | None = None


class TodoWriteInput(StrictModel):
    # New simple form: {"steps": ["inspect", "edit", "verify"]}.
    # Keep the former {"todos": [...]} form for old sessions and tool scripts.
    steps: list[str] | None = Field(default=None, max_length=20)
    todos: list[TodoStepInput] | None = Field(default=None, max_length=20)

    @model_validator(mode="after")
    def require_one_form(self):
        if (self.steps is None) == (self.todos is None):
            raise ValueError("Provide exactly one of steps or todos (never both).")
        return self


class TodoAdvanceInput(StrictModel):
    # Optional 1-based guard; ordinary calls can simply use {}.
    expected_step: int | None = Field(default=None, ge=1, le=20)


class TodoUpdateInput(StrictModel):
    id: str
    action: Literal["claim", "complete", "add_dependencies"]
    add_blocked_by: list[str] = Field(default_factory=list)


class ApplyInput(StrictModel):
    patch_id: str


def read_source(policy, bus, progress: dict[str, ReadProgress], args: ReadInput,
                *, agent: str = "Tool", source: str | None = None) -> dict:
    """Read through the repository policy while recording evidence in the caller's map.

    A child agent must never write the parent's persisted read_progress or TODO state.
    """
    if source is None:
        source = policy.read(args.path)
    path = policy.path(args.path).relative_to(policy.root).as_posix()
    lines = source.splitlines()
    total = len(lines)
    requested_end = args.end_line or args.start_line + 199
    if requested_end < args.start_line:
        raise ValueError(
            f"Invalid line range {args.start_line}-{requested_end}: "
            "end_line must be >= start_line."
        )
    if args.start_line > total:
        if not (total == 0 and args.start_line == 1):
            raise ValueError(
                f"Start line {args.start_line} exceeds EOF ({total} lines) "
                f"for {path}. File already reached EOF; do not request more lines."
            )
    end = min(requested_end, total, args.start_line + 499)
    fingerprint = hashlib.sha256(source.encode("utf-8")).hexdigest()
    progress_info = record_read(progress, path, fingerprint, total, args.start_line, end)
    result = {
        "path": path,
        "start_line": args.start_line,
        "end_line": end,
        "requested_end_line": requested_end,
        "total_lines": total,
        "eof": end == total,
        "content": "\n".join(f"{i}: {lines[i - 1]}" for i in range(args.start_line, end + 1)),
        **progress_info,
    }
    if args.start_line <= end:
        bus.emit("EvidenceFound", agent, path=path,
                 start_line=args.start_line, end_line=end)
    return result


def patch_tools(policy, propose: Callable[[PatchSpec], dict], *,
                read_text: Callable[[str], str] | None = None,
                is_file: Callable[[str], bool] | None = None) -> tuple[Tool, ...]:
    """Bind file changes to a proposal or a Worker draft."""
    read = read_text or policy.read
    exists = is_file or (lambda path: policy.path(path).is_file())

    async def generate(args: PatchSpec):
        return propose(args)

    async def write(args: WriteInput):
        return propose(PatchSpec(rationale=args.rationale,
                                 changes=[FileChange(path=args.path, content=args.content)]))

    async def edit(args: EditInput):
        source = read(args.path)
        if source.count(args.old_text) != 1:
            raise ValueError("old_text must match exactly once.")
        return await write(WriteInput(path=args.path,
                                      content=source.replace(args.old_text, args.new_text, 1),
                                      rationale=args.rationale))

    async def delete(args: DeleteInput):
        if not exists(args.path):
            raise ValueError(f"Cannot delete a missing or non-regular file: {args.path}")
        return propose(PatchSpec(rationale=args.rationale,
                                 changes=[FileChange(path=args.path, content=None)]))

    return (
        Tool("generate_patch", "Propose a group of full UTF-8 file replacements or deletions; never writes source.",
             PatchSpec, "proposal", generate),
        Tool("write_file", "Propose creating or replacing one file; never writes source.",
             WriteInput, "proposal", write),
        Tool("edit_file", "Propose one exact text replacement; never writes source.",
             EditInput, "proposal", edit),
        Tool("delete_file", "Propose deleting one existing regular repository file; never writes source.",
             DeleteInput, "proposal", delete),
    )


def install_tools(runtime: Runtime) -> None:
    policy, bus, registry = runtime.policy, runtime.bus, runtime.registry

    async def list_files(args: ListInput):
        prefix = policy.path(args.prefix)
        found = [p.relative_to(policy.root).as_posix() for p in policy.files()
                 if p.is_relative_to(prefix)]
        return {"files": found[:args.limit], "truncated": len(found) > args.limit}

    async def read_file(args: ReadInput):
        # The main agent owns persisted read evidence; subagents use a separate map.
        return read_source(policy, bus, runtime.session.task.read_progress, args)

    def todo_state_result():
        task = runtime.session.task
        ready = [
            item.id for item in task.todos if item.status == "pending"
            and all(next(other.status == "completed" for other in task.todos
                         if other.id == dep) for dep in item.blocked_by)
        ]
        return {
            "todos": [item.model_dump() for item in task.todos],
            "ready_task_ids": ready,
            "rendered": render_todos(task.todos),
            "note": "Todo states are model-authored planning, not proof of tests or edits. "
                    "Read-file completion additionally requires successful 1..EOF coverage.",
        }

    def simple_todo_result(previous: list) -> dict:
        """Compact tool result; full DAG/UUID data stays in SQLite and /todos."""
        current = runtime.session.task.todos
        active = next((i for i, item in enumerate(current)
                       if item.status == "in_progress"), None)
        newly_completed = [f"T{i + 1}" for i, item in enumerate(current)
                           if item.status == "completed" and
                           (i >= len(previous) or previous[i].status != "completed")]
        return {
            "completed": newly_completed,
            "current": f"T{active + 1}" if active is not None else None,
            "all_completed": bool(current) and all(item.status == "completed" for item in current),
            "plan": render_todo_brief(current),
            "note": "Todo is planning state, NOT proof that edits or tests succeeded.",
        }

    def save_todo_change(proposed: list):
        runtime.session.task.todos = proposed
        runtime._todo_rounds_since_update = 0
        bus.emit("TodosUpdated", "Coding", todos=[item.model_dump() for item in proposed])

    async def todo_write(args: TodoWriteInput):
        previous = runtime.session.task.todos
        if args.steps is not None:
            proposed = create_simple_plan(previous, args.steps,
                                          runtime.session.task.read_progress, actor="Coding")
            if proposed != previous:
                save_todo_change(proposed)
            return simple_todo_result(previous)
        proposed = apply_todo_write(previous, args.todos,
                                    runtime.session.task.read_progress, actor="Coding")
        save_todo_change(proposed)
        return todo_state_result()  # Backward-compatible S10 response.

    async def todo_advance(args: TodoAdvanceInput):
        previous = runtime.session.task.todos
        proposed = advance_todo(previous, runtime.session.task.read_progress,
                                actor="Coding", expected_step=args.expected_step)
        if proposed != previous:
            save_todo_change(proposed)
        return simple_todo_result(previous)

    async def todo_update(args: TodoUpdateInput):
        # Stable short handles are safer for model use; retained UUID support
        # keeps old sessions, S10 DAG tasks and scripted callers compatible.
        def resolve_todo_ref(ref: str) -> str:
            if ref.upper().startswith("T") and ref[1:].isdigit():
                position = int(ref[1:])
                if not 1 <= position <= len(runtime.session.task.todos):
                    raise ValueError(f"Unknown Todo reference {ref}; "
                                     f"valid: T1..T{len(runtime.session.task.todos)}")
                return runtime.session.task.todos[position - 1].id
            if ref not in {item.id for item in runtime.session.task.todos}:
                raise ValueError(
                    f"Unknown Todo ID: {ref}. "
                    "Use short references T1, T2, ... from the persisted plan "
                    "(or call todo_advance for a sequential plan)."
                )
            return ref

        identifier = resolve_todo_ref(args.id)
        dependencies = [resolve_todo_ref(ref) for ref in args.add_blocked_by]
        proposed = update_todo(runtime.session.task.todos, runtime.session.task.read_progress,
                               identifier, args.action, actor="Coding",
                               add_blocked_by=dependencies)
        save_todo_change(proposed)
        return todo_state_result()

    async def search_code(args: SearchInput):
        matches = []
        for number, path in enumerate(policy.files()):
            if number % 64 == 0:
                await asyncio.sleep(0)
            try:
                lines = policy.read(path.relative_to(policy.root).as_posix()).splitlines()
            except (UnicodeDecodeError, ValueError):
                continue
            for i, line in enumerate(lines, 1):
                if args.query.casefold() in line.casefold():
                    matches.append({"path": path.relative_to(policy.root).as_posix(),
                                    "line": i, "text": line[:1000]})
                    if len(matches) >= args.limit:
                        return {"matches": matches, "truncated": True}
        return {"matches": matches, "truncated": False}

    async def knowledge(args: SearchInput):
        result = await runtime.index.search(args.query, min(args.limit, 20))
        for item in result["results"]:
            bus.emit("EvidenceFound", "RAG", path=item["path"], start_line=item["start_line"],
                     end_line=item["end_line"])
        if result["degraded"]:
            bus.emit("RetrievalDegraded", "RAG", reason=result["degraded"])
        return result

    async def read_tool_output(args: ReadToolOutputInput):
        from repopilot.core.context import ToolOutputArchive
        # Resolve against the active session, never against model-provided paths.
        return ToolOutputArchive(runtime.settings.state_dir, runtime.session.session_id).read(
            args.output_id, args.start, args.limit)

    async def diff(args: Empty):
        patch = runtime.session.task.patch
        return patch.model_dump() if patch else {"diff": "", "message": "No pending patch."}

    async def apply(args: ApplyInput):
        return await runtime.approve(args.patch_id)

    async def tests(args: Empty):
        return (await runtime.test_workspace(feedback=False)).model_dump()

    async def status(args: Empty):
        code, out, err, timeout = await run_process(["git", "-c", "core.fsmonitor=false", "status", "--short"],
                                                   policy.root, 20)
        if code:
            raise ValueError("git status failed: " + err[:2000])
        return {"stdout": out, "timed_out": timeout}

    async def git_diff(args: Empty):
        code, out, err, timeout = await run_process(["git", "-c", "core.fsmonitor=false", "diff", "--no-ext-diff", "--no-textconv"],
                                                   policy.root, 20)
        if code:
            raise ValueError("git diff failed: " + err[:2000])
        return {"stdout": out, "timed_out": timeout}

    for tool in [
        Tool("list_files", "List repository files, excluding secrets and generated files.", ListInput, "read", list_files),
        Tool("todo_write", "For ordinary multi-step work use {steps:[\"inspect\",\"edit\",\"verify\"]}. Creates a persisted sequential plan, auto-claims T1; never supply IDs. Repeating an identical plan is safe. Legacy advanced mode accepts {todos:[{content,status,blocked_by}]} with no model IDs.", TodoWriteInput, "read", todo_write),
        Tool("todo_advance", "After completing the current step, atomically mark it completed and claim the next ready Todo. Use {} or {expected_step:1} to guard against stale/repeated calls. No UUIDs. Keeps owner, dependency, and verified read_file checks.", TodoAdvanceInput, "read", todo_advance),
        Tool("todo_update", "Advanced DAG/legacy operations only. id accepts T1/T2 (from plan order) or an existing persisted UUID; action=add_dependencies, claim, complete. Normal sequential work should use todo_advance. Does not bypass owner/dependency/read-evidence checks.", TodoUpdateInput, "read", todo_update),
        Tool("read_file", "Read UTF-8 source with line numbers, total_lines, EOF and overlap feedback; end_line past EOF is clipped, start_line past EOF gives an actionable error.", ReadInput, "read", read_file),
        Tool("search_code", "Search literal keywords in repository text.", SearchInput, "read", search_code),
        Tool("search_knowledge", "Retrieve AST/document chunks with BM25 + dense RRF; requires an index.", SearchInput, "read", knowledge, 60),
        *patch_tools(policy, lambda spec: runtime.propose(spec).model_dump()),
        Tool("read_tool_output", "Read a bounded character range from an archived tool result by output_id.",
             ReadToolOutputInput, "read", read_tool_output),
        Tool("show_diff", "Show the current patch and its approval hash.", Empty, "read", diff),
        Tool("apply_patch", "Human-only: apply reviewed Patch (direct worktree or verified copy by mode).", ApplyInput, "human", apply),
        Tool("run_tests", "Run fixed pytest in a trusted worktree or verified copy.", Empty, "test", tests, 125),
        Tool("git_status", "Read Git status without running repository hooks.", Empty, "read", status),
        Tool("git_diff", "Read Git diff without external diff or text conversion.", Empty, "read", git_diff),
    ]:
        registry.register(tool)
    install_bash_tool(runtime)
