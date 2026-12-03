from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from typing import Any

from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from repopilot import __version__

from repopilot.cli.commands import dispatch
from repopilot.cli.completion import RepoCompleter, file_references
from repopilot.cli.renderer import Renderer
from repopilot.core.runtime import Runtime


async def cancellable(operation: Awaitable[Any], prompt: PromptSession) -> Any:
    """Input and Rich Live have separate phases; capture cancellation without a second UI."""
    task = asyncio.create_task(operation)
    line = ""

    def read_keys():
        nonlocal line
        for key in prompt.input.read_keys():
            if key.key in {Keys.ControlC, Keys.ControlD}:
                task.cancel()
            elif key.key == Keys.Enter:
                if line.strip() == "/cancel":
                    task.cancel()
                line = ""
            elif isinstance(key.data, str):
                line = (line + key.data)[-100:]

    with prompt.input.raw_mode(), prompt.input.attach(read_keys):
        return await task


def pending_shell_requests(runtime: Runtime):
    """Return unresolved requests only; never select a completed approval."""
    return [request for request in runtime.session.shell_requests.values()
            if request.state == "pending"]


def shell_reply_command(answer: str, runtime: Runtime) -> str | None:
    """Map an explicit y/n to an exact request. Never approve ambiguously.

    The existing /approve-shell path still checks the request hash, current
    policy, executable and working directory before running anything.
    """
    if answer.casefold() not in {"y", "n"}:
        return None
    pending = pending_shell_requests(runtime)
    if not pending:
        return None  # No approval pending: this is ordinary chat input.
    if len(pending) != 1:
        raise ValueError("Multiple shell requests pending; inspect /shell-requests and use "
                         "/approve-shell <hash> or /reject-shell <hash>.")
    action = "/approve-shell" if answer.casefold() == "y" else "/reject-shell"
    return f"{action} {pending[0].request_id}"


def pending_patch(runtime: Runtime):
    task = runtime.session.task
    return task.patch if task.patch and task.status == "approval_required" and not task.approved_hash else None


def approval_reply_command(answer: str, runtime: Runtime) -> str | None:
    """Short y/n approval of exactly one pending action; never ambiguous."""
    reply = answer.casefold()
    patch = pending_patch(runtime)
    shells = pending_shell_requests(runtime)
    if reply in {"y", "n"} and patch and shells:
        raise ValueError("Both Bash and Patch approvals are pending; use explicit full-hash commands.")
    if shells:
        return shell_reply_command(answer, runtime)
    if patch:
        if reply == "y":
            return "/approve " + patch.patch_id
        if reply == "n":
            return "/reject " + patch.patch_id
        if reply == "d":
            return "/diff --full"
        if reply == "f":
            return "/diff --stat"
    return None


async def repl(runtime: Runtime, renderer: Renderer, prompt: PromptSession | None = None) -> None:
    bindings = KeyBindings()

    @bindings.add("escape", "enter")
    def newline(event):
        event.current_buffer.insert_text("\n")

    if prompt is None:
        history = runtime.settings.state_dir / "input.history"
        prompt = PromptSession(history=FileHistory(str(history)), completer=RepoCompleter(runtime.policy),
                               key_bindings=bindings, complete_while_typing=False)
    renderer.interactive = True
    renderer.repo_root = runtime.session.repo
    # Normally launch() supplies the renderer as Runtime(listener=renderer.event).
    # When a caller constructs Runtime separately and passes it to repl(), ensure
    # the same review events reach the screen before any y/n approval prompt.
    # A missing ShellApprovalRequested event must never hide the command being approved.
    added_renderer_listener = renderer.event not in runtime.bus.listeners
    if added_renderer_listener:
        runtime.bus.listeners.append(renderer.event)
    renderer.console.print(f"RepoPilot v{__version__} • {runtime.session.mode} • {runtime.policy.mode}")
    if runtime.policy.allow_shell and runtime.policy.mode != "read-only":
        renderer.console.print("Bash enabled: deny-list and context review apply; sensitive commands require approval.")
    renderer.console.print("Repository: " + runtime.session.repo)
    renderer.console.print("Model: " + (runtime.settings.model or "unconfigured") + " • /help for commands")
    # Restored pending requests must show their exact command before y/n.
    outstanding = pending_shell_requests(runtime)
    if len(outstanding) == 1:
        renderer.show_shell_request(outstanding[0])
    elif len(outstanding) > 1:
        renderer.console.print("Multiple Bash approvals pending; inspect /shell-requests.", style="yellow")
    paste: list[str] | None = None
    try:
        while True:
            try:
                if paste is not None:
                    label = "… "
                elif pending_patch(runtime) and pending_shell_requests(runtime):
                    label = "Multiple approvals pending; inspect /status > "
                elif pending_patch(runtime):
                    label = "Apply proposed Patch? [y/n/d/f] > "
                elif len(pending_shell_requests(runtime)) == 1:
                    label = "Approve pending Bash? [y/n] > "
                else:
                    label = "> "
                text = await prompt.prompt_async(label)
            except KeyboardInterrupt:
                renderer.console.print("Input cleared. /exit quits.")
                continue
            except EOFError:
                break
            text = text.strip()
            if text == "/exit":
                break
            if paste is not None:
                if text != "/send":
                    paste.append(text)
                    continue
                text, paste = "\n".join(paste), None
            if not text:
                continue
            if text == "/paste":
                paste = []
                renderer.console.print("Enter lines; /send submits, /exit abandons paste and exits.")
                continue
            try:
                shortcut = approval_reply_command(text, runtime)
                if shortcut is not None:
                    text = shortcut
                elif (pending_shell_requests(runtime) or pending_patch(runtime)) and not text.startswith("/"):
                    renderer.console.print(
                        "A Bash command or file Patch is waiting for approval. Enter y/n, "
                        "or inspect /diff or /shell-requests first.",
                        style="yellow")
                    continue
                if text.startswith("/"):
                    running = await cancellable(dispatch(text, runtime, renderer), prompt)
                    if not running:
                        break
                else:
                    expanded = file_references(text, runtime.policy)
                    renderer.console.print("Working… Ctrl+C or /cancel + Enter cancels.")
                    result = await cancellable(runtime.run(
                        expanded, original_user_text=text), prompt)
                    renderer.result(result)
            except asyncio.CancelledError:
                renderer.close()
                runtime.persist()
                renderer.console.print("Operation cancelled; state saved.")
            except (ValueError, PermissionError, OSError) as error:
                renderer.close()
                renderer.console.print(str(error), markup=False, style="red")
    finally:
        renderer.close()
        if added_renderer_listener:
            runtime.bus.listeners.remove(renderer.event)
        await runtime.close()
