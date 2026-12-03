import asyncio
import json
import shutil
from pathlib import Path

from repopilot.config import Settings
from repopilot.core.models import ModelReply, ToolCall
from repopilot.core.runtime import Runtime
from repopilot.evaluation import runner
from repopilot.evaluation.runner import RetrievalQuery, evaluate_retrieval
from conftest import ScriptedProvider


def scripted_fixture_replies():
    fixture = Path(__file__).parent.parent / "examples" / "buggy_calculator"
    content = (fixture / "calculator.py").read_text().replace("abs(a) / abs(b)", "a / b")
    patch = {"rationale": "preserve signed arithmetic", "changes": [{"path": "calculator.py", "content": content}]}
    return [
        ModelReply(calls=[ToolCall(id="read", name="read_file", arguments='{"path":"calculator.py"}')], tokens=10),
        ModelReply(calls=[ToolCall(id="patch", name="generate_patch", arguments=json.dumps(patch))], tokens=10),
    ]


def test_complete_single_approval_real_tests_and_recovery(tmp_path):
    source = Path(__file__).parent.parent / "examples" / "buggy_calculator"
    repo = tmp_path / "calculator"
    shutil.copytree(source, repo, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    settings = Settings(state_dir=tmp_path / "state", model="explicit-test-double", edit_mode="verified")
    runtime = Runtime(repo, settings, mode="single", trust_tests=True,
                      provider=ScriptedProvider(scripted_fixture_replies()))

    async def check():
        result = await runtime.run("Fix wrong signs without weakening tests")
        assert result.status == "approval_required"
        assert not runtime.session.task.test
        await runtime.approve(result.patch_id)
        assert runtime.session.task.test.success
        assert "5 passed" in runtime.session.task.test.stdout
        assert "abs(a)" in (repo / "calculator.py").read_text()
        sid = runtime.session.session_id
        await runtime.close()
        resumed = Runtime(repo, settings, session_id=sid, mode="single", trust_tests=True,
                          provider=ScriptedProvider([]))
        assert (await resumed.run("", resume=True)).status == "completed"
        assert not resumed.provider.requests
        resumed.commit(result.patch_id)
        assert "return a / b" in (repo / "calculator.py").read_text()
        await resumed.close()
    asyncio.run(check())


def test_benchmark_records_real_pytest_without_fabricated_usage(tmp_path, monkeypatch):
    original_runtime = runner.Runtime

    def build(*args, **kwargs):
        return original_runtime(*args, **kwargs, provider=ScriptedProvider(scripted_fixture_replies()))
    monkeypatch.setattr(runner, "Runtime", build)
    suite = Path(__file__).parent.parent / "examples" / "agent_tasks.json"
    settings = Settings(api_key="explicit-test-double", model="test-double", state_dir=tmp_path / "state")
    report = asyncio.run(runner.run_suite(suite, tmp_path / "output", settings, ["single"], True, True, "none"))
    record = report["records"][0]
    # Show the actual benchmark failure reason when location/recovery differs
    # across Windows / Linux, instead of hiding it behind a bare False.
    assert record["located"], record
    assert record["repaired"], record
    assert report["records"][0]["tokens"] == 20
    assert (tmp_path / "output" / "report.json").exists()


def test_unavailable_dense_evaluation_has_no_metrics(runtime_factory):
    runtime = runtime_factory()

    async def check():
        await runtime.index.build()
        records = await evaluate_retrieval(runtime, [RetrievalQuery(query="add", relevant_files=["app.py"])])
        assert records[0]["metrics"]["recall_at_5"] == 1
        assert records[1]["metrics"] is None and records[1]["degraded"]
        assert records[2]["metrics"] is None and records[2]["effective_mode"] == "bm25"
    asyncio.run(check())
