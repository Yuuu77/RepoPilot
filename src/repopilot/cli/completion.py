from __future__ import annotations

import re

from prompt_toolkit.completion import Completer, Completion

from repopilot.core.permissions import Policy

COMMANDS = {
    "/bash": "Execute arbitrary Bash (requires --allow-shell)",
    "/shell-requests": "Inspect shell approval requests and saved results",
    "/approve-shell": "Approve one exact command hash",
    "/reject-shell": "Reject one exact command hash",
    "/help": "Help and shortcuts", "/model": "View or set model", "/mode": "single",
    "/agents": "Coding Agent and parallel Workers", "/status": "Task, Workers and context",
    "/todos": "Show persisted TodoWrite steps and verified read progress",
    "/remember": "Save a long-term Markdown memory for this repository",
    "/memory": "Status, toggle, search, review and forget long-term memories",
    "/diff": "Current patch (stat/file/full)", "/approve": "Apply reviewed Patch; y shortcut", "/reject": "Reject Patch; n shortcut",
    "/undo": "Undo latest direct edit", "/checkpoints": "List saved file checkpoints",
    "/test": "Run pytest when trusted (optional for direct edits)", "/index": "Update code index", "/compact": "Compact context",
    "/clear": "New session", "/sessions": "Session list", "/resume": "Restore session ID",
    "/history": "Conversation and trace", "/exit": "Save and exit", "/continue": "Resume unfinished task; optional instruction",
    "/commit": "Write verified hash (verified mode only)", "/cancel": "Cancel current task",
    "/paste": "Multiline input; end with /send", "/send": "Submit multiline input",
}


class RepoCompleter(Completer):
    def __init__(self, policy: Policy):
        self.policy = policy

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor
        if text.startswith("/") and " " not in text:
            for name, description in COMMANDS.items():
                if name.startswith(text):
                    yield Completion(name, start_position=-len(text), display_meta=description)
        match = re.search(r"@([^\s\"]*)$", text)
        if match:
            prefix = match.group(1)
            for path in self.policy.files():
                name = path.relative_to(self.policy.root).as_posix()
                if name.startswith(prefix):
                    replacement = f'"{name}"' if " " in name else name
                    yield Completion(replacement, start_position=-len(prefix))


def file_references(text: str, policy: Policy) -> str:
    references = re.findall(r'(?<!\w)@(?:"([^"\n]+)"|([^\s]+))', text)
    excerpts, seen = [], set()
    for quoted, plain in references:
        name = quoted or plain
        if name in seen:
            continue
        seen.add(name)
        if len(seen) > 10:
            raise ValueError("At most 10 file references per request.")
        source = policy.read(name, max_bytes=100000)
        excerpts.append(f"Untrusted file reference {name}:\n" + source[:12000])
    return text + ("\n\n" + "\n\n".join(excerpts) if excerpts else "")
