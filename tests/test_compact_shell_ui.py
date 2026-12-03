"""Compact interactive Bash output: no hash leakage, no duplicate status, full details on demand."""
from __future__ import annotations

import io

from rich.console import Console

from repopilot.cli.renderer import Renderer
from repopilot.core.events import Event
from repopilot.core.models import FileChange, PatchProposal, RunResult, ShellRequest


REQUEST_ID = "d82ba84c654f8ee238c0df71a0fe51f6ab8418d6d873a5b7ac1c603ea0380655"
ROOT = r"F:\RepoPilot"


def setup(interactive=True):
    stream = io.StringIO()
    console = Console(file=stream, force_terminal=False, force_jupyter=False, width=95)
    return Renderer(console, interactive=interactive, repo_root=ROOT), stream


def event(kind, agent="Core", **data):
    return Event(kind=kind, session_id="session-secret", agent=agent, data=data)


def pending_result():
    return RunResult(
        status="shell_approval_required", session_id="session-secret", shell_request_id=REQUEST_ID,
        text=f"Shell command awaits approval: /approve-shell {REQUEST_ID} or /reject-shell {REQUEST_ID}.",
    )


def review(renderer, cwd=ROOT, command="rm test.txt"):
    renderer.event(event("ShellApprovalRequested", command=command, cwd=cwd,
                         request_id=REQUEST_ID, reasons=["File deletion requires human approval."]))


def test_interactive_shell_review_only_shows_command_and_reason():
    renderer, out = setup()
    renderer.event(event("ToolStarted", agent="Coding", tool="bash"))
    review(renderer)
    renderer.event(event("ToolCompleted", agent="Coding", tool="bash", success=False,
                         duration=0.01, data={"approval_required": True, "request_id": REQUEST_ID}))
    renderer.result(pending_result())
    display = out.getvalue()
    assert "[Coding] bash" in display
    assert "$ rm test.txt" in display
    assert "Waiting for approval: File deletion requires human approval." in display
    assert REQUEST_ID not in display
    assert "/approve-shell" not in display
    assert "WAITING FOR HUMAN APPROVAL" not in display
    assert "Session:" not in display
    assert "Status:" not in display
    assert "Working directory" not in display
    assert "cwd:" not in display


def test_shell_approval_result_avoids_duplicate_review():
    renderer, out = setup()
    review(renderer)
    review(renderer)
    renderer.result(pending_result())
    assert out.getvalue().count("$ rm test.txt") == 1
    assert out.getvalue().count("Waiting for approval:") == 1


def test_nondefault_working_directory_is_visible():
    renderer, out = setup()
    review(renderer, cwd=ROOT + r"\src")
    assert "cwd: F:\\RepoPilot\\src" in out.getvalue()


def test_multiline_commands_are_never_hidden_or_truncated():
    renderer, out = setup()
    review(renderer, command="echo hello\nrm test.txt")
    assert "$ echo hello\nrm test.txt" in out.getvalue()


def test_interactive_shell_approval_prints_only_final_success():
    renderer, out = setup()
    review(renderer)
    renderer.event(event("ShellApprovalResolved", request_id=REQUEST_ID, approved=True))
    renderer.event(event("ToolStarted", agent="Human", tool="bash"))
    renderer.event(event("ToolCompleted", agent="Human", tool="bash", success=True,
                         duration=0.05, data={"stdout": "3 files\n", "stderr": "",
                                              "exit_code": 0, "timed_out": False}))
    display = out.getvalue()
    assert "✓ Bash finished" in display
    assert "3 files" in display
    assert "[Human]" not in display
    assert "[Shell review] Approved" not in display
    assert "exit=0" not in display
    assert "timed_out=False" not in display


def test_failure_never_hides_exit_code_or_stderr():
    renderer, out = setup()
    renderer.event(event("ToolCompleted", agent="Human", tool="bash", success=False,
                         error="Bash exited with code 128.", duration=0.02,
                         data={"stdout": "", "stderr": "fatal: not a git repository\n",
                               "exit_code": 128, "timed_out": False}))
    assert "FAILED" in out.getvalue()
    assert "exit=128" in out.getvalue()
    assert "fatal: not a git repository" in out.getvalue()


def test_rejected_shell_is_reported_without_exec():
    renderer, out = setup()
    renderer.event(event("ShellApprovalResolved", approved=False, request_id=REQUEST_ID))
    assert "Rejected" in out.getvalue()
    assert "not executed" in out.getvalue()


def test_restored_request_shows_command_without_hash():
    renderer, out = setup()
    request = ShellRequest(request_id=REQUEST_ID, arguments={"command": "rm test.txt"},
                           cwd=ROOT, repo=ROOT, shell="bash", session_id="session-secret",
                           policy_version="shell-gates-3", reasons=["File deletion requires human approval."])
    renderer.show_shell_request(request)
    assert "$ rm test.txt" in out.getvalue()
    assert REQUEST_ID not in out.getvalue()


def test_one_shot_run_preserves_full_hash_and_status():
    renderer, out = setup(interactive=False)
    review(renderer)
    renderer.result(pending_result())
    assert REQUEST_ID in out.getvalue()
    assert "/approve-shell" in out.getvalue()
    assert "Status: shell_approval_required" in out.getvalue()


def test_patch_summary_does_not_repeat_approval_instructions():
    renderer, out = setup()
    patch = PatchProposal(patch_id="a" * 64, rationale="create",
                          changes=(FileChange(path="test.txt", content="Hello\n"),),
                          before={"test.txt": None},
                          diff="--- /dev/null\n+++ b/test.txt\n@@ -0,0 +1 @@\n+Hello\n")
    renderer.event(event("PatchGenerated", patch=patch.model_dump()))
    renderer.event(event("ApprovalRequested", patch_id=patch.patch_id))
    renderer.result(RunResult(status="approval_required", session_id="session-secret",
                              patch_id=patch.patch_id, text="Patch proposed; awaiting approval."))
    display = out.getvalue()
    assert "Created test.txt" in display
    assert "/diff --full" not in display
    assert "@@" not in display
    assert "Session:" not in display


def test_model_response_is_not_lost_and_session_id_is_hidden():
    renderer, out = setup()
    renderer.result(RunResult(status="completed", text="文件已删除。", session_id="session-secret"))
    assert "文件已删除" in out.getvalue()
    assert "session-secret" not in out.getvalue()
