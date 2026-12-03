import asyncio

import pytest

from repopilot.core.models import FileChange, ModelReply, PatchSpec, ToolCall
from repopilot.core.permissions import Policy
from repopilot.tools.edit_tools import proposal, verify_patch
from repopilot.tools.test_tools import run_process


def spec(content="def add(a, b):\n    return a + b\n"):
    return PatchSpec(rationale="Correct arithmetic", changes=[FileChange(path="app.py", content=content)])


def test_proposal_has_diff_and_never_writes(runtime_factory):
    runtime = runtime_factory()
    patch = runtime.propose(spec())
    assert "-    return a - b" in patch.diff and "+    return a + b" in patch.diff
    assert "return a - b" in runtime.policy.read("app.py")
    verify_patch(patch, patch.patch_id)


def test_tamper_invalidates_approval(runtime_factory):
    runtime = runtime_factory()
    patch = runtime.propose(spec())
    patch.changes[0].content = "malicious"
    with pytest.raises(PermissionError):
        asyncio.run(runtime.approve(patch.patch_id))


def test_old_hash_cannot_approve_revised_patch(runtime_factory):
    runtime = runtime_factory()
    old = runtime.propose(spec())
    current = runtime.propose(spec("def add(a, b):\n    return b + a\n"))
    assert old.patch_id != current.patch_id
    with pytest.raises(PermissionError):
        asyncio.run(runtime.approve(old.patch_id))
    assert not runtime.session.task.workspace


def test_source_change_blocks_patch(runtime_factory):
    runtime = runtime_factory()
    patch = runtime.propose(spec())
    (runtime.policy.root / "app.py").write_text("concurrent edit")
    with pytest.raises(PermissionError):
        asyncio.run(runtime.approve(patch.patch_id))


def test_approval_copy_idempotent_and_no_commit_without_test(runtime_factory):
    runtime = runtime_factory()
    patch = runtime.propose(spec())
    first = asyncio.run(runtime.approve(patch.patch_id))
    second = asyncio.run(runtime.approve(patch.patch_id))
    assert first["workspace"] == second["workspace"] and second["already_applied"]
    assert "return a - b" in runtime.policy.read("app.py")
    with pytest.raises(PermissionError):
        runtime.commit(patch.patch_id)


def test_reject_cannot_apply(runtime_factory):
    runtime = runtime_factory()
    patch = runtime.propose(spec())
    runtime.reject(patch.patch_id)
    with pytest.raises(PermissionError):
        asyncio.run(runtime.approve(patch.patch_id))


def test_approved_copy_real_pytest_and_commit(runtime_factory):
    runtime = runtime_factory(trust_tests=True)
    (runtime.policy.root / "test_app.py").write_text("from app import add\ndef test_sum():\n    assert add(2, 3) == 5\n")
    patch = runtime.propose(spec())
    asyncio.run(runtime.approve(patch.patch_id))
    assert runtime.session.task.test.success
    assert "1 passed" in runtime.session.task.test.stdout
    assert "return a - b" in runtime.policy.read("app.py")
    runtime.commit(patch.patch_id)
    assert "return a + b" in runtime.policy.read("app.py")
    runtime.commit(patch.patch_id)  # No replay.


def test_concurrent_original_or_copy_changes_block_commit(runtime_factory):
    runtime = runtime_factory(trust_tests=True)
    (runtime.policy.root / "test_app.py").write_text("def test_ok():\n    assert True\n")
    patch = runtime.propose(spec())
    asyncio.run(runtime.approve(patch.patch_id))
    (runtime.policy.root / "another.py").write_text("new source")
    with pytest.raises(PermissionError):
        runtime.commit(patch.patch_id)


def test_failing_pytest_feedback_creates_new_unapproved_hash(runtime_factory):
    revised = spec()
    runtime = runtime_factory([ModelReply(calls=[ToolCall(id="fix", name="generate_patch", arguments=revised.model_dump_json())])], trust_tests=True)
    (runtime.policy.root / "test_app.py").write_text("from app import add\ndef test_sum():\n    assert add(2, 3) == 5\n")
    wrong = runtime.propose(spec("def add(a, b):\n    return a * b\n"))
    runtime.session.task.goal = "Fix add"
    asyncio.run(runtime.approve(wrong.patch_id))
    task = runtime.session.task
    assert task.status == "approval_required"
    assert task.patch.patch_id != wrong.patch_id
    assert task.approved_hash is None and task.attempts == 1
    assert "failed" in task.feedback
    with pytest.raises(PermissionError):
        asyncio.run(runtime.approve(wrong.patch_id))


def test_failed_tests_stop_at_retry_limit(runtime_factory):
    runtime = runtime_factory(trust_tests=True)
    runtime.settings.max_retries = 0
    (runtime.policy.root / "test_app.py").write_text("def test_fail():\n    assert False\n")
    patch = runtime.propose(spec())
    asyncio.run(runtime.approve(patch.patch_id))
    assert runtime.session.task.status == "verification_failed"
    assert not runtime.session.task.test.success


def test_no_newline_diff(repo):
    (repo / "app.py").write_bytes(b"old")
    patch = proposal(Policy(repo), spec("new"))
    assert "\\ No newline at end of file" in patch.diff


def test_create_and_delete_preview(runtime_factory):
    runtime = runtime_factory()
    patch = runtime.propose(PatchSpec(rationale="replace", changes=[
        FileChange(path="app.py", content=None), FileChange(path="new.py", content="pass\n")]))
    asyncio.run(runtime.approve(patch.patch_id))
    workspace = Policy(__import__("pathlib").Path(runtime.session.task.workspace))
    assert not workspace.path("app.py").exists()
    assert workspace.read("new.py") == "pass\n"
    assert runtime.policy.path("app.py").exists()


def test_process_timeout_and_bounded_output(tmp_path):
    import sys
    code, out, err, timed_out = asyncio.run(run_process([sys.executable, "-c", "print('x'*10000); import time; time.sleep(2)"],
                                                       tmp_path, 0.1, limit=100))
    assert timed_out and code != 0
    assert len(out) < 200
