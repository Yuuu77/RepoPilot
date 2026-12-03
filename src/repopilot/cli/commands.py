from __future__ import annotations

import json

from rich.text import Text

from repopilot.agents.roles import ROLES
from repopilot.cli.completion import COMMANDS
from repopilot.cli.diff_view import render_diff
from repopilot.cli.renderer import Renderer
from repopilot.core.models import Session
from repopilot.core.runtime import Runtime


async def dispatch(text: str, runtime: Runtime, renderer: Renderer) -> bool:
    command, _, argument = text.strip().partition(" ")
    argument = argument.strip()
    console = renderer.console
    if command == "/exit":
        return False
    if command == "/help":
        for name, detail in COMMANDS.items():
            console.print(Text(f"{name:12} {detail}"))
        console.print("Enter submits; Alt+Enter inserts a newline; Tab completes; Ctrl+C cancels a running task; Ctrl+D exits when idle. /paste then /send is the multiline alternative.")
        console.print("For a single pending Bash command or Patch, y approves and n rejects; hashes remain available.")
        console.print("Patch review: /diff --stat | /diff --file PATH | /diff --full; /undo restores the latest direct edit.")
    elif command == "/model":
        if argument:
            runtime.settings.model = argument
            runtime.session.model = argument
        console.print(Text("Model: " + (runtime.settings.model or "unconfigured")))
    elif command == "/mode":
        if argument:
            if argument != "single":
                raise ValueError("Usage: /mode single")
            if runtime.session.task.status in {"approval_required", "applied", "applying"} or runtime.session.task.agent_continuation:
                raise ValueError("Finish the pending patch before changing mode.")
            runtime.session.mode = argument
        console.print("Mode: " + runtime.session.mode)
    elif command == "/agents":
        for name, role in ROLES.items():
            console.print(Text(f"{name}: {role}"))
        if runtime.settings.worker_enabled:
            console.print(Text("Workers: task(tasks=[...]) runs up to "
                               f"{runtime.settings.worker_max_concurrency} jobs concurrently. "
                               "Coding reviews candidate patches and handles approvals."))
        console.print(Text("Current stage: " + runtime.session.task.stage))
    elif command == "/status":
        task = runtime.session.task
        budget = runtime.coding_context_budget()
        console.print_json(data={"session_id": runtime.session.session_id, "repo": runtime.session.repo,
            "model": runtime.session.model, "mode": runtime.session.mode, "permission": runtime.policy.mode,
            "trust_tests": runtime.policy.trust_tests, "status": task.status, "stage": task.stage,
            "edit_mode": runtime.session.edit_mode, "checkpoint_id": task.checkpoint_id,
            "allow_shell": runtime.policy.allow_shell and runtime.policy.mode != "read-only",
            "model_calls": task.model_calls, "tool_calls": task.tool_calls,
            "resume_after_patch_approval": task.resume_after_patch_approval,
            "missing_required_worker_files": task.missing_required_worker_files(),
            "worker_enabled": runtime.settings.worker_enabled,
            "worker_max_concurrency": runtime.settings.worker_max_concurrency,
            "worker_max_turns": runtime.settings.worker_max_turns,
            "worker_batches": [
                {"batch_id": batch.batch_id, "workers": [
                    {"worker_id": worker.worker_id, "label": worker.label, "status": worker.status,
                     "required": worker.required, "resolution": worker.resolution,
                     "recalled_memory_ids": worker.recalled_memory_ids,
                     "has_candidate": worker.candidate is not None, "error": worker.error}
                    for worker in batch.workers]}
                for batch in task.worker_batches
            ],
            "tokens": task.tokens if task.usage_known else None,
            "summary_calls": task.summary_calls,
            "summary_completed": task.summary_completed,
            "summary_tokens": task.summary_tokens if task.summary_usage_known else None,
            "summary_input_tokens": task.summary_input_tokens if task.summary_split_known else None,
            "summary_output_tokens": task.summary_output_tokens if task.summary_split_known else None,
            "summary_elapsed_seconds": round(task.summary_elapsed, 3),
            "summary_token_share_pct": (round(100 * task.summary_tokens / task.tokens, 2)
                                         if task.usage_known and task.summary_usage_known and task.tokens else None),
            "todo_count": len(task.todos),
            "verified_read_file_count": len(task.read_progress),
            "memory_enabled": runtime.memory_enabled,
            "memory_auto_extract": runtime.memory_auto_extract,
            "recalled_memory_count": (len(runtime.recalled_memory_records()) if runtime.memory_enabled else 0),
            "memory_extract_calls": task.memory_extract_calls,
            "memory_extract_completed": task.memory_extract_completed,
            "memory_extract_tokens": (task.memory_extract_tokens if task.memory_extract_usage_known else None),
            "memory_extract_elapsed_seconds": round(task.memory_extract_elapsed, 3),
            # Legacy field remains session-messages-only for compatibility.
            "context_chars": len(json.dumps(runtime.session.messages)),
            "request_context_chars": budget["total"],
            "context_budget_breakdown": budget,
            "context_limit_chars": runtime.settings.context_chars,
            "patch_id": task.patch.patch_id if task.patch else None, "workspace": task.workspace})
        console.print_json(data={"pending_shell_requests": [r.request_id for r in runtime.session.shell_requests.values()
                                                           if r.state == "pending"]})
    elif command == "/remember":
        # Explicit human instruction only; not an LLM tool.
        scope, _, rest = argument.partition(" ")
        if scope not in {"project", "global"}:
            scope, rest = "project", argument
        if not rest.strip():
            raise ValueError("Usage: /remember [project|global] [key | ]<text>")
        raw_key, marker, content = rest.partition(" | ")
        if marker:
            key = raw_key.strip()
            content = content.strip()
        else:
            key, content = None, rest.strip()
        record, plan = await runtime.remember_memory(scope=scope, key=key, content=content)
        output = {"saved": record.model_dump(), "consolidation": plan.report()}
        if runtime.legacy_memory:
            output["vector_sync"] = await runtime.sync_memory_vectors()
            output["vector_degraded"] = runtime.memory_retriever.last_degraded
        else:
            output["catalog"] = str(runtime.memory_store.index_path)
        console.print_json(data=output)
    elif command == "/memory":
        action, _, rest = argument.partition(" ")
        rest = rest.strip()
        store, repo_id = runtime.memory_store, runtime.memory_repo_id
        if action in {"", "status"}:
            if rest:
                raise ValueError("Usage: /memory status")
            records = store.visible(repo_id, include_candidates=True)
            status = {
                "enabled": runtime.memory_enabled,
                "auto_extract": runtime.memory_auto_extract,
                "consolidation_enabled": runtime.settings.memory_consolidation_enabled,
                "top_k": runtime.settings.memory_top_k,
                "max_chars": runtime.settings.memory_max_chars,
                "last_retrieval_mode": runtime.memory_retriever.last_mode,
                "last_retrieval_degraded": runtime.memory_retriever.last_degraded,
                "active_count": sum(r.status == "active" for r in records),
                "candidate_count": sum(r.status == "candidate" for r in records),
                "recalled_memory_ids": [record.id for record in runtime.recalled_memory_records()],
            }
            if runtime.legacy_memory:
                status.update(retrieval_strategy=runtime.settings.memory_retrieval_strategy,
                              support_enabled=runtime.settings.memory_support_enabled,
                              support_checked=runtime.session.task.memory_support_checked)
            else:
                status.update(retrieval_strategy="markdown_llm", catalog=str(store.index_path),
                              selector_model=runtime.settings.memory_selector_model or runtime.settings.model)
            console.print_json(data=status)
        elif action in {"on", "off"}:
            if rest:
                raise ValueError("Usage: /memory on|off")
            runtime.session.memory_enabled_override = (action == "on")
            task = runtime.session.task
            need_support = (runtime.legacy_memory and runtime.settings.memory_support_enabled
                            and not task.memory_support_checked)
            if action == "on" and task.goal and (not runtime.recalled_memory_records() or need_support):
                await runtime.recall_memories_async(task.original_user_text or task.goal)
            console.print("Automatic recall " + ("enabled" if action == "on" else "disabled")
                          + " for this session; saved memories are retained.")
        elif action == "auto":
            if rest not in {"on", "off"}:
                raise ValueError("Usage: /memory auto on|off")
            runtime.session.memory_auto_extract_override = rest == "on"
            console.print("Automatic candidate extraction " + ("enabled" if rest == "on" else "disabled")
                          + "; extracted records still require /memory approve.")
        elif action in {"list", "review"}:
            if rest:
                raise ValueError("Usage: /memory list|review")
            items = store.visible(repo_id, include_candidates=action == "review")
            items = [r for r in items if r.status == ("candidate" if action == "review" else "active")]
            console.print_json(data=[{
                "id": item.id, "scope": item.scope, "kind": item.kind,
                "key": item.key, "description": item.description,
                "status": item.status,
            } for item in items])
        elif action == "show":
            if not rest:
                raise ValueError("Usage: /memory show <memory_id>")
            record = store.get_visible(rest, repo_id)
            if record is None:
                raise ValueError("Memory not found or outside this repository's scope.")
            console.print_json(data=record.model_dump())
        elif action == "reindex":
            if rest:
                raise ValueError("Usage: /memory reindex")
            if runtime.legacy_memory:
                result = await runtime.sync_memory_vectors()
                console.print_json(data={"vector_sync": result,
                                         "degraded": runtime.memory_retriever.last_degraded,
                                         "mode": "hybrid-ready" if result is not None else "bm25-only"})
            else:
                console.print_json(data={"catalog": str(store.index_path),
                                         "indexed": store.rebuild_index(), "mode": "markdown_llm"})
        elif action == "search":
            if not rest:
                raise ValueError("Usage: /memory search <keywords>")
            result = await runtime.search_memories(rest, manual=True)
            console.print_json(data={
                "mode": result.mode,
                "degraded": result.degraded,
                "results": [r.model_dump() for r in result.records],
            })
        elif action in {"forget", "approve", "reject"}:
            if not rest or " " in rest:
                raise ValueError(f"Usage: /memory {action} <memory_id>")
            if action == "forget":
                deleted = store.forget(rest, repo_id)
                if runtime.legacy_memory:
                    await runtime.sync_memory_vectors()
                runtime._refresh_selected_memories()
                console.print(f"Deleted {deleted} version(s) of the memory.")
            elif action == "approve":
                record, plan = await runtime.approve_memory_candidate(rest)
                output = {"approved": record.id, "consolidation": plan.report()}
                if runtime.legacy_memory:
                    await runtime.sync_memory_vectors()
                    output["vector_degraded"] = runtime.memory_retriever.last_degraded
                console.print_json(data=output)
            else:
                store.reject(rest, repo_id)
                console.print("Rejected and deleted candidate: " + rest)
        else:
            raise ValueError("Usage: /memory [status|on|off|auto on|auto off|list|search TEXT|reindex|show ID|review|approve ID|reject ID|forget ID]")
    elif command == "/todos":
        from repopilot.core.todos import is_complete
        if argument:
            raise ValueError("Usage: /todos")
        console.print_json(data={
            "todos": [item.model_dump() for item in runtime.session.task.todos],
            "verified_file_reads": {
                path: {"total_lines": info.total_lines, "ranges": info.ranges,
                       "complete": is_complete(info)}
                for path, info in runtime.session.task.read_progress.items()
            },
        })
    elif command == "/diff":
        patch = runtime.session.task.patch
        if not patch:
            console.print("No current Patch. Use /checkpoints for past applied changes.")
        elif argument == "--stat":
            render_diff(console, patch, mode="stat")
        elif argument == "--full":
            render_diff(console, patch, mode="full")
        elif argument.startswith("--file "):
            path = argument[len("--file "):].strip().strip('"')
            if not path:
                raise ValueError("Usage: /diff --file <relative path>")
            render_diff(console, patch, mode="full", path=path)
        elif not argument:
            render_diff(console, patch)
        else:
            raise ValueError("Usage: /diff [--stat | --full | --file <relative path>]")
        if patch:
            console.print(Text("Full approval hash: " + patch.patch_id, style="dim"))
    elif command in {"/approve", "/reject", "/commit"}:
        if not argument:
            raise ValueError(f"Usage: {command} <full patch hash>; inspect /diff first.")
        if command == "/approve":
            approval = await runtime.approve(argument)
            if (runtime.session.edit_mode == "direct"
                    and approval["status"] == "paused"
                    and runtime.session.task.resume_after_patch_approval):
                # The Patch has already been durably applied with its undo
                # checkpoint. A cancelled/failed continuation must never
                # reapply the Patch; /continue can resume this same task.
                console.print("Patch approved. Main Agent continuing the original task...")
                renderer.result(await runtime.run(runtime.session.task.goal, resume=True))
            else:
                renderer.result(runtime.result())
        elif command == "/reject":
            runtime.reject(argument)
            renderer.result(runtime.result())
        else:
            runtime.commit(argument)
            renderer.result(runtime.result())
    elif command == "/undo":
        if argument:
            raise ValueError("Usage: /undo (undo the most recent applied Patch in this session)")
        result = runtime.undo()
        console.print(Text("Restored " + ", ".join(result["files"]), style="green"))
        console.print(Text("Checkpoint " + result["checkpoint_id"] + " marked undone.", style="dim"))
    elif command == "/checkpoints":
        if argument:
            raise ValueError("Usage: /checkpoints")
        console.print_json(data=runtime.checkpoints())
    elif command == "/test":
        await runtime.test_workspace()
        renderer.result(runtime.result())
    elif command == "/bash":
        if not argument:
            raise ValueError("Usage: /bash <command>; start with --allow-shell to authorize execution.")
        result = await runtime.registry.execute("bash", json.dumps({"command": argument}), "Human", actor="human")
        if not result.success and result.data is None:
            raise ValueError(result.error)
    elif command == "/shell-requests":
        console.print_json(data=[r.model_dump() for r in runtime.session.shell_requests.values()])
    elif command in {"/approve-shell", "/reject-shell"}:
        if not argument:
            raise ValueError(f"Usage: {command} <full request hash>; inspect /shell-requests.")
        if command == "/approve-shell":
            await runtime.shell_approvals.approve(argument)
        else:
            runtime.shell_approvals.reject(argument)
        continuation = runtime.session.task.agent_continuation
        if continuation and continuation["request_id"] == argument:
            renderer.result(await runtime.run(runtime.session.task.goal, resume=True))
    elif command == "/index":
        console.print_json(data=await runtime.index.build())
    elif command == "/compact":
        report = await runtime.compact()
        console.print(f"Context: {report['before']} -> {report['after']} chars; "
                      f"micro={report['micro']}, snipped={report['snipped']}, "
                      f"LLM summary={report['summarized']}.")
    elif command == "/clear":
        runtime.persist()
        runtime.session = Session(repo=runtime.session.repo, model=runtime.settings.model,
                                  mode=runtime.session.mode, permission=runtime.policy.mode,
                                  edit_mode=runtime.settings.edit_mode)
        runtime.bus.session_id = runtime.session.session_id
        console.print("New session: " + runtime.session.session_id)
    elif command == "/sessions":
        console.print_json(data=runtime.store.list(runtime.session.repo))
    elif command == "/resume":
        if not argument:
            raise ValueError("Usage: /resume <session ID>; use /sessions.")
        runtime.resume_session(argument)
        renderer.last_shell_review_id = None
        renderer.last_patch_review_id = None
        renderer.repo_root = runtime.session.repo
        # A resumed approval remains safe only when its command is visible.
        pending = [r for r in runtime.session.shell_requests.values() if r.state == "pending"]
        if len(pending) == 1:
            renderer.show_shell_request(pending[0])
        elif len(pending) > 1:
            console.print("Multiple Bash approvals pending; inspect /shell-requests.", style="yellow")
        renderer.result(runtime.result())
    elif command == "/history":
        console.print_json(data={"summary": runtime.session.summary, "messages": runtime.session.messages,
                                "trace": runtime.store.events(runtime.session.session_id)})
    elif command == "/continue":
        if not runtime.session.task.goal:
            raise ValueError("No unfinished task to continue.")
        renderer.result(await runtime.run(
            runtime.session.task.goal, resume=True,
            continue_instruction=argument or "Continue the unfinished Todo steps, starting with the first ready task."
        ))
    elif command == "/cancel":
        console.print("No task is running.")
    else:
        raise ValueError("Unknown command; use /help.")
    runtime.persist()
    return True
