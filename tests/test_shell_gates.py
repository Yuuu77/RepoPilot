from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

from repopilot.cli.commands import dispatch
from repopilot.cli.main import app
from repopilot.cli.renderer import Renderer
from repopilot.core.models import ModelReply, ToolCall
from repopilot.core.shell_approval import request_hash
from repopilot.core.shell_policy import review_shell
from repopilot.core.runtime import Runtime
from conftest import ScriptedProvider


DENIED = [
    "sudo id", "/usr/bin/sudo id", "s\\udo id", "'su''do' id", "$'\\x73udo' id",
    "env X=1 sudo id", "command sudo id", "nice -n 5 sudo id", "timeout 5 sudo id",
    "rm -rf /", "rm -r -f -- /", "/bin/rm --recursive --force //", "rm -rf /*",
    "rm -rf /./", "rm -rf /tmp/..", "rm -rf --no-preserve-root x",
    "rm -rf \"$ROOT\"", "rm -rf $(printf /)", "bash -c 'sudo id'", "sh -c 'rm -rf /'",
    "echo ok; sudo id", "printf '%s' \"$(sudo id)\"", "(sudo id)", "sudo id; (",
    "eval 'sudo id'", "eval 'rm -rf /'", "printf 'sudo id' | bash", "echo 'rm -rf /' | sh",
    "bash <<EOF\nsudo id\nEOF", "f() { sudo id; }; f",
]


@pytest.mark.parametrize("command", DENIED)
def test_deny_list_never_starts_subprocess(runtime_factory, monkeypatch, command):
    runtime = runtime_factory(allow_shell=True)
    from repopilot.tools import shell_tools

    async def forbidden(*args, **kwargs):
        pytest.fail("Denied command reached subprocess runner")
    monkeypatch.setattr(shell_tools, "run_process", forbidden)
    result = asyncio.run(runtime.registry.execute("bash", json.dumps({"command": command}), "Coding"))
    assert not result.success and result.data["denied"]
    assert not runtime.session.shell_requests


@pytest.mark.parametrize("command", ["pwd", "echo sudo", "printf 'rm -rf /'", "command -v sudo",
    "cat <<EOF\nsudo id\nEOF", "printf x > local.txt", "printf x >&2", "printf x | cat"])
def test_literal_text_is_not_a_forbidden_command(repo, command):
    assert review_shell(command, repo, repo).action == "allow"


@pytest.mark.parametrize("command", ["rm app.py", "rm -f app.py", "printf x >../outside",
    "printf x &>../outside", "printf x >>/tmp/outside", "tee ../outside", "touch ../outside",
    "mv app.py ../outside", "cd sub; touch file", "env -C /tmp touch file",
    "python -c 'print(1)'", "git reset --hard", "printf '%s' \"$PWD\"", "bash script.sh"])
def test_sensitive_operations_pause_before_any_effect(runtime_factory, monkeypatch, command):
    runtime = runtime_factory(allow_shell=True)
    from repopilot.tools import shell_tools

    async def forbidden(*args, **kwargs):
        pytest.fail("Pending command reached subprocess runner")
    monkeypatch.setattr(shell_tools, "run_process", forbidden)
    result = asyncio.run(runtime.registry.execute("bash", json.dumps({"command": command}), "Coding"))
    assert not result.success and result.data["approval_required"]
    request = runtime.session.shell_requests[result.data["request_id"]]
    assert request.state == "pending" and request.result is None
    assert runtime.policy.path("app.py").exists()


def pending(runtime, command):
    result = asyncio.run(runtime.registry.execute("bash", json.dumps({"command": command}), "Coding"))
    assert result.data["approval_required"]
    return result.data["request_id"]


def test_real_delete_only_after_exact_approval(runtime_factory):
    runtime = runtime_factory(allow_shell=True)
    request_id = pending(runtime, "rm app.py")
    with pytest.raises(ValueError):
        asyncio.run(runtime.shell_approvals.approve(request_id[:12]))
    assert runtime.policy.path("app.py").exists()
    result = asyncio.run(runtime.shell_approvals.approve(request_id))
    assert result.success and not runtime.policy.path("app.py").exists()
    assert runtime.session.shell_requests[request_id].state == "completed"


def test_user_rejects_without_execution(runtime_factory):
    runtime = runtime_factory(allow_shell=True)
    request_id = pending(runtime, "rm app.py")
    result = runtime.shell_approvals.reject(request_id)
    assert not result.success and runtime.policy.path("app.py").exists()
    with pytest.raises(PermissionError):
        asyncio.run(runtime.shell_approvals.approve(request_id))


def test_tampered_command_or_parameters_invalidates_hash(runtime_factory):
    runtime = runtime_factory(allow_shell=True)
    request_id = pending(runtime, "rm app.py")
    runtime.session.shell_requests[request_id].arguments["command"] = "sudo id"
    with pytest.raises(PermissionError, match="hash"):
        asyncio.run(runtime.shell_approvals.approve(request_id))
    assert runtime.policy.path("app.py").exists()


def test_approval_cannot_override_a_deny_rule(runtime_factory):
    runtime = runtime_factory(allow_shell=True)
    request_id = pending(runtime, "rm app.py")
    request = runtime.session.shell_requests.pop(request_id)
    request.arguments["command"] = "sudo id"
    request.request_id = request_hash(request)
    runtime.session.shell_requests[request.request_id] = request
    with pytest.raises(PermissionError, match="Deny-list"):
        asyncio.run(runtime.shell_approvals.approve(request.request_id))


def test_one_approval_one_execution_and_new_request_needs_new_hash(runtime_factory):
    runtime = runtime_factory(allow_shell=True)
    command = "eval 'printf x >> marker.txt'"
    request_id = pending(runtime, command)
    asyncio.run(runtime.shell_approvals.approve(request_id))
    asyncio.run(runtime.shell_approvals.approve(request_id))
    assert runtime.policy.read("marker.txt") == "x"
    new_id = pending(runtime, command)
    assert new_id != request_id
    assert runtime.policy.read("marker.txt") == "x"


def test_current_permissions_still_apply_after_session_resume(runtime_factory):
    runtime = runtime_factory(allow_shell=True)
    request_id = pending(runtime, "rm app.py")
    runtime.policy.allow_shell = False
    runtime.resume_session(runtime.session.session_id)
    with pytest.raises(PermissionError):
        asyncio.run(runtime.shell_approvals.approve(request_id))


def test_running_request_is_never_replayed(runtime_factory):
    runtime = runtime_factory(allow_shell=True)
    request_id = pending(runtime, "rm app.py")
    runtime.session.shell_requests[request_id].state = "running"
    runtime.persist()
    runtime.resume_session(runtime.session.session_id)
    with pytest.raises(PermissionError):
        asyncio.run(runtime.shell_approvals.approve(request_id))
    assert runtime.policy.path("app.py").exists()


def test_agent_pauses_batch_then_receives_exact_execution_result(runtime_factory):
    runtime = runtime_factory([
        ModelReply(calls=[ToolCall(id="danger", name="bash", arguments='{"command":"rm app.py"}'),
                          ToolCall(id="later", name="bash", arguments='{"command":"printf should-not-run > later.txt"}')]),
        ModelReply(text="User-approved deletion completed"),
    ], allow_shell=True)

    async def check():
        result = await runtime.run("Delete app.py")
        assert result.status == "shell_approval_required" and result.exit_code == 3
        assert not runtime.policy.path("later.txt").exists()
        assert len(runtime.provider.requests) == 1
        request_id = runtime.session.task.agent_continuation["request_id"]
        assert (await runtime.run("", resume=True)).status == "shell_approval_required"
        await runtime.shell_approvals.approve(request_id)
        assert (await runtime.run("", resume=True)).status == "completed"
        messages = runtime.provider.requests[-1][0]
        result_message = next(m for m in messages if m.get("tool_call_id") == "danger")
        assert json.loads(result_message["content"])["data"]["exit_code"] == 0
        assert not runtime.session.task.agent_continuation
    asyncio.run(check())


def test_rejected_command_result_goes_back_to_agent(runtime_factory):
    runtime = runtime_factory([ModelReply(calls=[ToolCall(id="danger", name="bash", arguments='{"command":"rm app.py"}')]),
                               ModelReply(text="Deletion rejected; file preserved")], allow_shell=True)
    asyncio.run(runtime.run("Delete app.py"))
    request_id = runtime.session.task.agent_continuation["request_id"]
    runtime.shell_approvals.reject(request_id)
    asyncio.run(runtime.run("", resume=True))
    assert "User rejected" in runtime.provider.requests[-1][0][-1]["content"]
    assert runtime.policy.path("app.py").exists()


def test_approval_slash_command_continues_agent(runtime_factory):
    runtime = runtime_factory([ModelReply(calls=[ToolCall(id="danger", name="bash", arguments='{"command":"rm app.py"}')]),
                               ModelReply(text="Done")], allow_shell=True)
    asyncio.run(runtime.run("Delete app.py"))
    request_id = runtime.session.task.agent_continuation["request_id"]
    renderer = Renderer(Console(file=io.StringIO()))
    asyncio.run(dispatch("/approve-shell " + request_id, runtime, renderer))
    assert runtime.session.task.status == "completed"


def test_noninteractive_mode_reports_pending_approval(repo, tmp_path, monkeypatch):
    import repopilot.cli.main as main
    actual_runtime = main.Runtime

    def create(*args, **kwargs):
        # In the default direct-edit mode, Bash rm is correctly denied because
        # deletion must use an undoable Patch. Test interactive-free approval
        # using a command that requires review but is not a file edit.
        return actual_runtime(*args, **kwargs, provider=ScriptedProvider([
            ModelReply(calls=[ToolCall(id="danger", name="bash", arguments='{"command":"python -V"}')])]))
    monkeypatch.setattr(main, "Runtime", create)
    result = CliRunner().invoke(app, ["run", "inspect", "--repo", str(repo), "--state-dir", str(tmp_path / "state"), "--allow-shell", "--json"])
    assert result.exit_code == 3
    assert json.loads(result.stdout)["status"] == "shell_approval_required"
    assert json.loads(result.stdout)["shell_request_id"]
    assert (repo / "app.py").exists()


def test_literal_dollar_filename_is_reviewed_not_root_denied(repo):
    assert review_shell("rm -rf '$literal_filename'", repo, repo).action == "approve"


@pytest.mark.parametrize("command", ["cat .env", "cat .ENV", "cat ../private.txt", "printf x > .env", "printf x > .ENV"])
def test_protected_paths_require_review(repo, command):
    assert review_shell(command, repo, repo).action == "approve"


def test_symlinked_write_outside_workspace_requires_review(repo, tmp_path):
    try:
        (repo / "link.txt").symlink_to(tmp_path / "outside.txt")
    except OSError:
        pytest.skip("Account cannot create symlinks")
    assert review_shell("printf x >link.txt", repo, repo).action == "approve"


def test_persistent_approval_restore_and_no_replay(runtime_factory, repo):
    runtime = runtime_factory([ModelReply(calls=[ToolCall(id="danger", name="bash", arguments='{"command":"rm app.py"}')])], allow_shell=True)
    asyncio.run(runtime.run("Delete app.py"))
    request_id = runtime.session.task.agent_continuation["request_id"]
    sid, settings = runtime.session.session_id, runtime.settings
    asyncio.run(runtime.close())
    restored = Runtime(repo, settings, session_id=sid, allow_shell=True,
                       provider=ScriptedProvider([ModelReply(text="Done after resume")]))

    async def check():
        assert (await restored.run("", resume=True)).status == "shell_approval_required"
        await restored.shell_approvals.approve(request_id)
        assert (await restored.run("", resume=True)).status == "completed"
        assert len(restored.provider.requests) == 1
        await restored.shell_approvals.approve(request_id)
        await restored.close()
    asyncio.run(check())


def test_concurrent_approval_executes_once(runtime_factory):
    runtime = runtime_factory(allow_shell=True)
    request_id = pending(runtime, "eval 'printf x >> marker.txt; sleep 0.05'")

    async def check():
        results = await asyncio.gather(runtime.shell_approvals.approve(request_id),
                                        runtime.shell_approvals.approve(request_id), return_exceptions=True)
        assert sum(isinstance(r, PermissionError) for r in results) == 1
        assert runtime.policy.read("marker.txt") == "x"
    asyncio.run(check())


def test_pending_recovery_never_replays_interrupted_execution(runtime_factory):
    runtime = runtime_factory([ModelReply(calls=[ToolCall(id="danger", name="bash", arguments='{"command":"rm app.py"}')])], allow_shell=True)
    asyncio.run(runtime.run("Delete app.py"))
    request_id = runtime.session.task.agent_continuation["request_id"]
    runtime.session.shell_requests[request_id].state = "running"
    result = asyncio.run(runtime.run("", resume=True))
    assert result.status == "failed" and "not replay" in result.text
    assert runtime.policy.path("app.py").exists()


def test_task_time_budget_blocks_execution_after_pause(runtime_factory):
    runtime = runtime_factory([ModelReply(calls=[ToolCall(id="danger", name="bash", arguments='{"command":"rm app.py"}')])], allow_shell=True)
    asyncio.run(runtime.run("Delete app.py"))
    request_id = runtime.session.task.agent_continuation["request_id"]
    runtime.session.task.elapsed = runtime.settings.max_seconds
    with pytest.raises(PermissionError, match="budget"):
        asyncio.run(runtime.shell_approvals.approve(request_id))
    assert runtime.policy.path("app.py").exists()

# The common repository-statistics workflow should not need human approval.
@pytest.mark.parametrize("command", [
    'find src -name "*.py" -type f',
    'find src -name "*.py" -type f -exec wc -l {} + | tail -1',
    'find src -name "*.py" -type f -exec wc -l {} + | sort -rn',
    'find src -maxdepth 4 -type f -name "*.py" -print | wc -l',
    'sort -rn',
    'sort --numeric-sort --reverse',
    'sort -n -r app.py',
])
def test_read_only_stats_are_automatically_allowed(repo, command):
    (repo / "src").mkdir(exist_ok=True)
    assert review_shell(command, repo, repo).action == "allow"


@pytest.mark.parametrize("command", [
    'find src -delete',
    'find src -exec touch created.txt {} +',
    'find src -exec python -c "print(1)" {} +',
    'find src -execdir wc -l {} +',
    'find src -name "*.py" -type f -exec wc -l {} + -delete',
    'find src -name "*.py" -type f -exec wc -c {} +',
    'find src -name "*.py" -type f -exec wc -l {} + -fprint report.txt',
    'find src -L -name "*.py" -type f',
    'find ../ -name "*.py" -type f',
    './find src -name "*.py" -type f',
    'find src -type f -exec wc -l {} + -exec sh -c "echo hi" {} +',
    'sort -o result.txt',
    'sort --output=result.txt',
    'sort -rnoresult.txt',
    'sort --compress-program=python',
    'sort ../private.txt',
    './sort -rn',
    'sort -rn > result.txt',
    'sort -rn < app.py',
    'find src -name "*.py" -type f -exec wc -l {} + | sort -rn > report.txt',
    'find src -name "*.py" -type f | tee result.txt',
    'wc --files0-from=/tmp/paths',
])
def test_stats_with_side_effects_or_opaque_options_need_approval(repo, command):
    (repo / "src").mkdir(exist_ok=True)
    assert review_shell(command, repo, repo).action == "approve"


@pytest.mark.parametrize("command", [
    'find src -exec sudo id {} +',
    'find src -exec rm -rf / {} +',
    'find src -exec sh -c "sudo id" {} +',
])
def test_find_dangerous_embedded_programs_still_denied(repo, command):
    (repo / "src").mkdir(exist_ok=True)
    assert review_shell(command, repo, repo).action == "deny"

