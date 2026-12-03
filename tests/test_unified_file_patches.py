"""Unified, undoable creation/edit/deletion through dedicated Patch tools.

Real Bash policy integration tests run on hosts with tree-sitter-bash installed.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from repopilot.agents.roles import CODING_TOOLS
from repopilot.core.models import ModelReply, TaskState, ToolCall
from repopilot.core.shell_policy import review_shell


def call(runtime, name: str, **kwargs):
    return asyncio.run(runtime.registry.execute(name, json.dumps(kwargs), "Coding", CODING_TOOLS))


def test_delete_proposal_approval_and_undo(runtime_factory):
    runtime = runtime_factory(edit_mode="direct")
    path = runtime.policy.root / "old file.txt"
    original = b"Original\nSecond line\n"
    path.write_bytes(original)

    result = call(runtime, "delete_file", path="old file.txt", rationale="Delete an obsolete file")
    assert result.success, result.error
    patch = runtime.session.task.patch
    assert patch is not None and patch.changes[0].content is None
    assert patch.before["old file.txt"] is not None
    assert "+++ /dev/null" in patch.diff
    assert path.read_bytes() == original  # Proposing cannot delete.
    assert runtime.checkpoints() == []

    approved = asyncio.run(runtime.approve(patch.patch_id))
    assert approved["status"] == "completed"
    assert not path.exists()
    assert len(runtime.checkpoints()) == 1
    assert runtime.checkpoints()[0]["state"] == "applied"

    undone = runtime.undo()
    assert undone["status"] == "undone"
    assert path.read_bytes() == original
    assert runtime.checkpoints()[0]["state"] == "undone"


def test_create_edit_delete_have_same_undo_stack(runtime_factory):
    runtime = runtime_factory(edit_mode="direct")
    path = runtime.policy.root / "lifecycle.txt"

    created = call(runtime, "write_file", path="lifecycle.txt", content="first", rationale="Create")
    assert created.success, created.error
    asyncio.run(runtime.approve(runtime.session.task.patch.patch_id))
    assert path.read_text() == "first"

    runtime.session.task = TaskState(goal="Edit")
    edited = call(runtime, "edit_file", path="lifecycle.txt", old_text="first", new_text="second",
                  rationale="Update")
    assert edited.success, edited.error
    asyncio.run(runtime.approve(runtime.session.task.patch.patch_id))
    assert path.read_text() == "second"

    runtime.session.task = TaskState(goal="Delete")
    deleted = call(runtime, "delete_file", path="lifecycle.txt", rationale="Remove")
    assert deleted.success, deleted.error
    asyncio.run(runtime.approve(runtime.session.task.patch.patch_id))
    assert not path.exists()

    # Exactly the same Checkpoint stack for all three operations.
    assert len(runtime.checkpoints()) == 3
    runtime.undo()
    assert path.read_text() == "second"
    runtime.undo()
    assert path.read_text() == "first"
    runtime.undo()
    assert not path.exists()


def test_verified_mode_delete_still_uses_existing_test_copy(runtime_factory):
    runtime = runtime_factory(edit_mode="verified")
    original = runtime.policy.path("app.py").read_bytes()
    result = call(runtime, "delete_file", path="app.py", rationale="Legacy verification")
    assert result.success
    patch = runtime.session.task.patch
    applied = asyncio.run(runtime.approve(patch.patch_id))
    assert applied["status"] == "applied"
    assert runtime.policy.path("app.py").read_bytes() == original
    assert runtime.session.task.workspace is not None
    assert not (Path(runtime.session.task.workspace) / "app.py").exists()
    assert runtime.checkpoints() == []  # verified workflow does not create direct-edit undo checkpoint


def test_delete_reject_keeps_file_and_stores_no_checkpoint(runtime_factory):
    runtime = runtime_factory(edit_mode="direct")
    path = runtime.policy.root / "app.py"
    original = path.read_bytes()
    result = call(runtime, "delete_file", path="app.py", rationale="Attempt removal")
    assert result.success
    patch = runtime.session.task.patch
    runtime.reject(patch.patch_id)
    assert path.read_bytes() == original
    assert runtime.checkpoints() == []


def test_delete_does_not_remove_missing_or_non_regular_targets(runtime_factory):
    runtime = runtime_factory(edit_mode="direct")
    root = runtime.policy.root
    (root / "a_folder").mkdir()
    for path in ("does-not-exist.txt", "a_folder"):
        result = call(runtime, "delete_file", path=path, rationale="Should fail")
        assert not result.success
        assert "non-regular" in result.error
    assert runtime.session.task.patch is None
    assert runtime.checkpoints() == []


@pytest.mark.parametrize("bad", ["../outside.txt", ".env", ".git/config", "C:\\Windows\\system.ini"])
def test_delete_respects_repository_path_policy(runtime_factory, bad):
    runtime = runtime_factory(edit_mode="direct")
    result = call(runtime, "delete_file", path=bad, rationale="Should fail")
    assert not result.success
    assert "PermissionError" in result.error
    assert runtime.session.task.patch is None


def test_delete_readonly_is_disallowed(runtime_factory):
    runtime = runtime_factory(edit_mode="direct", permission="read-only")
    result = call(runtime, "delete_file", path="app.py", rationale="Should fail")
    assert not result.success and "Read-only" in result.error
    assert runtime.policy.path("app.py").exists()


def test_model_sees_delete_and_uses_patch_not_bash(runtime_factory):
    response = ModelReply(calls=[ToolCall(
        id="delete-call", name="delete_file",
        arguments=json.dumps({"path": "app.py", "rationale": "User requested deletion"}),
    )])
    runtime = runtime_factory([response], edit_mode="direct", allow_shell=True)
    result = asyncio.run(runtime.run("Delete app.py"))
    assert result.status == "approval_required"
    assert runtime.policy.path("app.py").exists()
    assert not runtime.session.shell_requests
    exposed = {t["function"]["name"] for t in runtime.provider.requests[0][1]}
    assert "delete_file" in exposed
    assert "bash" in exposed
    assert "apply_patch" not in exposed
    assert "delete_file" in runtime.registry.tools
    assert "delete_file" in CODING_TOOLS


def test_model_can_recover_from_forbidden_bash_rm_and_propose_delete(runtime_factory, monkeypatch):
    from repopilot.core.shell_policy import ShellDecision
    from repopilot.tools import shell_tools

    # Validate the Agent Loop wiring independently of the external Bash parser.
    def policy_review(command, cwd, root, *, patch_only_files=False):
        assert command == "rm app.py" and patch_only_files
        return ShellDecision("deny", ("Bash rm is not undoable. Use delete_file.",))

    monkeypatch.setattr(shell_tools, "review_shell", policy_review)
    replies = [
        ModelReply(calls=[ToolCall(id="wrong-shell", name="bash",
                                   arguments=json.dumps({"command": "rm app.py"}))]),
        ModelReply(calls=[ToolCall(id="correct-tool", name="delete_file",
                                   arguments=json.dumps({"path": "app.py", "rationale": "Remove file"}))]),
    ]
    runtime = runtime_factory(replies, edit_mode="direct", allow_shell=True)
    result = asyncio.run(runtime.run("删除 app.py"))
    assert result.status == "approval_required"
    assert runtime.policy.path("app.py").exists()
    assert runtime.session.task.patch is not None
    assert runtime.session.task.patch.changes[0].content is None
    assert not runtime.session.shell_requests
    # Approval + undo remain the only actual file-modifying paths.
    asyncio.run(runtime.approve(runtime.session.task.patch.patch_id))
    assert not (runtime.policy.root / "app.py").exists()
    runtime.undo()
    assert (runtime.policy.root / "app.py").exists()


def test_undo_conflict_after_delete_never_discards_external_recreation(runtime_factory):
    runtime = runtime_factory(edit_mode="direct")
    path = runtime.policy.root / "app.py"
    proposal = call(runtime, "delete_file", path="app.py", rationale="Remove")
    assert proposal.success
    asyncio.run(runtime.approve(runtime.session.task.patch.patch_id))
    path.write_text("User recreated this file", encoding="utf-8")
    with pytest.raises(PermissionError, match="has changed"):
        runtime.undo()
    assert path.read_text() == "User recreated this file"
    assert runtime.checkpoints()[0]["state"] == "applied"


@pytest.mark.parametrize("command", [
    "rm app.py", "rm -f app.py", "bash -c 'rm app.py'",
    "printf data >app.py", "touch new.txt", "cp app.py backup.py",
    "mv app.py renamed.py", "sed -i 's/a/b/' app.py", r"find . -exec rm app.py \;",
])
def test_direct_shell_known_file_writes_are_blocked(repo, command):
    assert review_shell(command, repo, repo, patch_only_files=True).action == "deny"


@pytest.mark.parametrize("command", ["pwd", "cat app.py", "find . -type f", "printf message 2>/dev/null"])
def test_readonly_shell_queries_remain_allowed_in_direct_mode(repo, command):
    assert review_shell(command, repo, repo, patch_only_files=True).action == "allow"


def test_verified_mode_keeps_existing_shell_approval_semantics(repo):
    assert review_shell("rm app.py", repo, repo, patch_only_files=False).action == "approve"
    assert review_shell("printf hello >app.py", repo, repo, patch_only_files=False).action == "allow"


def test_shell_registry_rejects_rm_before_approval_in_direct_mode(runtime_factory):
    runtime = runtime_factory(edit_mode="direct", allow_shell=True)
    # A model choosing Bash incorrectly cannot delete the file or queue an approval.
    result = asyncio.run(runtime.registry.execute("bash", json.dumps({"command":"rm app.py"}), "Coding"))
    assert not result.success and result.data["denied"]
    assert "delete_file" in result.error
    assert runtime.policy.path("app.py").exists()
    assert not runtime.session.shell_requests
