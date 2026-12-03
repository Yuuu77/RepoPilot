"""Run one live task across memory, approval, session restore, and rollback."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

from repopilot.config import Settings
from repopilot.core.permissions import Policy
from repopilot.core.runtime import Runtime
from repopilot.tools.edit_tools import create_copy, manifest


TARGET = "reports/handoff.txt"
LINE = "HANDOFF=depot-sz-47"
GOAL = ("上一会话已经保存这个项目的交接规范。请根据交接规范在仓库中生成交接文件，只交付该文件。"
        "等我批准补丁后，继续当前任务，实际运行仓库的公开 pytest 并报告通过数。")


class CheckFailed(Exception):
    pass


@asynccontextmanager
async def open_runtime(repo: Path, settings: Settings, session_id: str | None = None):
    runtime = Runtime(repo, settings, permission="ask", trust_tests=True,
                      allow_shell=False, session_id=session_id)
    try:
        yield runtime
    finally:
        await runtime.close()


async def evaluate(output: Path, settings: Settings) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    settings = settings.model_copy(update={
        "state_dir": output / "state",
        "edit_mode": "direct",
        "worker_enabled": False,
        "memory_enabled": True,
        "memory_auto_extract": False,
        "memory_consolidation_enabled": False,
        "memory_retrieval_strategy": "bm25",
        "memory_support_enabled": False,
    })
    started = time.monotonic()
    report = {"goal": GOAL, "model": settings.model, "memory_retrieval": "bm25",
              "status": "failed", "checks": {}, "tokens": None, "model_calls": None}

    def check(name: str, passed: bool) -> None:
        report["checks"][name] = passed
        if not passed:
            raise CheckFailed(name)

    try:
        source = Path(__file__).resolve().parent / "repo"
        repo = output / "repository"
        original = create_copy(Policy(source), repo)
        policy = Policy(repo)
        async with open_runtime(repo, settings) as writer:
            memory, _ = await writer.remember_memory(
                scope="project", key="handoff-file",
                content=f"项目交接规范：交接文件为 {TARGET}。文件唯一一行是 {LINE}，行末保留一个换行。",
            )
            writer_id = writer.session.session_id

        other_repo = output / "other_repository"
        other_repo.mkdir()
        async with open_runtime(other_repo, settings) as writer:
            other_memory, _ = await writer.remember_memory(
                scope="project", key="handoff-file",
                content="项目交接规范：交接文件为 reports/other.txt。文件唯一一行是 HANDOFF=depot-hk-62。",
            )

        async with open_runtime(repo, settings) as agent:
            response = await agent.run(GOAL, original_user_text=GOAL)
            session_id = agent.session.session_id
            task = agent.session.task
            report["model_calls"] = task.model_calls
            report["tokens"] = task.tokens if task.usage_known else None
            report["agent_status"] = response.status
            check("fresh_session_recalled_project_memory",
                  session_id != writer_id and memory.id in task.recalled_memory_ids)
            check("other_project_memory_excluded", other_memory.id not in task.recalled_memory_ids)
            check("proposal_awaits_approval", response.status == "approval_required" and task.patch is not None)
            patch_id = task.patch.patch_id
            check("only_requested_file_proposed", [change.path for change in task.patch.changes] == [TARGET])
            check("workspace_unchanged_before_approval", manifest(policy) == original)

        async with open_runtime(repo, settings, session_id) as resumed:
            response = await resumed.run("", resume=True)
            check("pending_approval_restored_without_replay",
                  response.status == "approval_required" and response.patch_id == patch_id
                  and resumed.session.task.model_calls == report["model_calls"] and manifest(policy) == original)

            wrong_hash = ("1" if patch_id[0] == "0" else "0") + patch_id[1:]
            refused = False
            try:
                await resumed.approve(wrong_hash)
            except PermissionError:
                refused = True
            check("wrong_hash_rejected_without_write", refused and manifest(policy) == original)

            await resumed.approve(patch_id)
            applied = manifest(policy)
            changed = {path for path in original.keys() | applied.keys() if original.get(path) != applied.get(path)}
            check("approved_file_matches_memory",
                  changed == {TARGET} and (repo / TARGET).read_bytes() in {
                      (LINE + "\n").encode("utf-8"), (LINE + "\r\n").encode("utf-8")})

            checkpoint_count = len(resumed.checkpoints())
            try:
                await resumed.approve(patch_id)
            except PermissionError:
                pass
            check("duplicate_approval_has_no_side_effect",
                  len(resumed.checkpoints()) == checkpoint_count and manifest(policy) == applied)

            response = await resumed.run("", resume=True)
            task = resumed.session.task
            report["model_calls"] = task.model_calls
            report["tokens"] = task.tokens if task.usage_known else None
            report["final_agent_status"] = response.status
            verified = bool(task.test and task.test.success and "5 passed" in task.test.stdout
                            and response.status == "completed" and manifest(policy) == applied)

            undone = resumed.undo()
            check("undo_restored_original_workspace", undone["status"] == "undone" and manifest(policy) == original)
            check("real_public_pytest_passed_after_approval", verified)

        report["status"] = "passed"
    except CheckFailed as error:
        report["failed_check"] = str(error)
    except Exception as error:
        report["error_type"] = type(error).__name__
    report["elapsed_seconds"] = round(time.monotonic() - started, 3)
    (output / "lifecycle.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    settings = Settings.load()
    settings.require_model()
    result = asyncio.run(evaluate(args.output.resolve(), settings))
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
