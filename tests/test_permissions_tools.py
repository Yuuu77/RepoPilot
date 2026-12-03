import asyncio
import json

import pytest

from repopilot.cli.completion import file_references
from repopilot.core.models import ModelReply, ToolCall
from repopilot.core.permissions import Policy


@pytest.mark.parametrize("path", ["../outside", "sub/../../outside", "/etc/passwd", "C:\\Windows\\file",
    "\\\\server\\share\\file", "file.py:stream", ".git/config", ".env", "secret.pem", "\\device", "bad\x00"])
def test_path_rejected(repo, path):
    with pytest.raises(PermissionError):
        Policy(repo).path(path)


def test_windows_relative_and_unicode(repo):
    (repo / "中文 folder").mkdir()
    path = repo / "中文 folder" / "hello world.py"
    path.write_text("名字 = 'UTF-8'", encoding="utf-8")
    assert Policy(repo).path("中文 folder\\hello world.py") == path
    assert "UTF-8" in file_references('@"中文 folder/hello world.py" explain', Policy(repo))


def test_symlink_boundary(repo, tmp_path):
    (tmp_path / "secret").write_text("secret")
    try:
        (repo / "link.py").symlink_to(tmp_path / "secret")
    except OSError:
        pytest.skip("This account cannot create symlinks; Windows may require Developer Mode.")
    with pytest.raises(PermissionError):
        Policy(repo).read("link.py")
    assert "link.py" not in [p.name for p in Policy(repo).files()]


def test_secret_scan(repo):
    (repo / ".env").write_text("API_KEY=private")
    (repo / ".env.example").write_text("API_KEY=")
    assert {p.name for p in Policy(repo).files()} == {"app.py", ".env.example"}


@pytest.mark.parametrize("name,args", [("unknown", "{}"), ("read_file", "bad-json"),
    ("read_file", '{"path":"app.py","start_line":"1"}'),
    ("read_file", '{"path":"app.py","unexpected":true}')])
def test_tool_validation(runtime_factory, name, args):
    runtime = runtime_factory()
    result = asyncio.run(runtime.registry.execute(name, args, "Coding"))
    assert not result.success
    assert result.error and result.duration >= 0


def test_tools_and_real_source(runtime_factory):
    runtime = runtime_factory()

    async def check():
        listed = await runtime.registry.execute("list_files", "{}", "Coding")
        assert listed.data["files"] == ["app.py"]
        read = await runtime.registry.execute("read_file", '{"path":"app.py","start_line":2,"end_line":2}', "Coding")
        assert read.data["content"] == "2:     return a - b"
        search = await runtime.registry.execute("search_code", '{"query":"def add"}', "Coding")
        assert search.data["matches"][0]["line"] == 1
        denied = await runtime.registry.execute("apply_patch", '{"patch_id":"fake"}', "Coding")
        assert not denied.success and "human" in denied.error
        tests = await runtime.registry.execute("run_tests", "{}", "Coding")
        assert not tests.success
    asyncio.run(check())


def test_multitool_loop_returns_results(runtime_factory):
    first = ModelReply(calls=[ToolCall(id="a", name="search_code", arguments='{"query":"add"}'),
                             ToolCall(id="b", name="read_file", arguments='{"path":"app.py"}')])
    runtime = runtime_factory([first, ModelReply(text="Bug at app.py:2")])
    result = asyncio.run(runtime.run("find bug"))
    assert result.status == "completed"
    assert runtime.session.task.tool_calls == 2
    request = runtime.provider.requests[-1][0]
    assert [m["tool_call_id"] for m in request if m["role"] == "tool"] == ["a", "b"]
    assert "return a - b" in request[-1]["content"]


def test_tool_budget_repairs_transcript(runtime_factory):
    runtime = runtime_factory([ModelReply(calls=[
        ToolCall(id="a", name="list_files", arguments="{}"),
        ToolCall(id="b", name="list_files", arguments="{}")])])
    runtime.settings.max_tool_calls = 1
    result = asyncio.run(runtime.run("search"))
    assert result.status == "failed"
    assert "Maximum tool" in result.text
    answers = [m for m in runtime.session.messages if m["role"] == "tool"]
    assert {m["tool_call_id"] for m in answers} == {"a", "b"}


def test_model_budget(runtime_factory):
    runtime = runtime_factory([ModelReply(calls=[ToolCall(id="a", name="list_files", arguments="{}")])])
    runtime.settings.max_model_calls = 1
    result = asyncio.run(runtime.run("search forever"))
    assert result.status == "failed"
    assert runtime.session.task.model_calls == 1


def test_readonly_proposals_blocked(runtime_factory):
    runtime = runtime_factory(permission="read-only")
    result = asyncio.run(runtime.registry.execute("write_file", json.dumps({"path": "new.py",
                       "content": "pass", "rationale": "test"}), "Coding"))
    assert not result.success
    assert not (runtime.policy.root / "new.py").exists()
