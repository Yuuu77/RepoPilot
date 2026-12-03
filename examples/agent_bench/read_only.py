"""Evaluate a live, read-only code question on the notices fixture."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from repopilot.config import Settings
from repopilot.core.permissions import Policy
from repopilot.core.runtime import Runtime
from repopilot.tools.edit_tools import create_copy, manifest


GOAL = ("我要接入订单通知，请只阅读当前仓库，告诉我 email_subject 和 chat_payload 定义在哪两个文件，"
        "以及它们收到 order_id='O-17' 和 labels=[' READY ', 'Urgent', 'ready', '  ', 'urgent', 'Overnight']"
        "时各自返回什么。请直接给一个 JSON 对象，包含 email_file、chat_file、email_result、chat_result 四个键。"
        "路径使用相对仓库的斜杠路径，不要修改文件。")
EXPECTED = {
    "email_file": "notices/email.py",
    "chat_file": "notices/chat.py",
    "email_result": "[O-17] ready, urgent, overnight",
    "chat_result": {"order_id": "O-17", "labels": ["ready", "urgent", "overnight"], "notify": True},
}


def parse_answer(text: str) -> dict | None:
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = "\n".join(text.splitlines()[1:-1])
    try:
        answer = json.loads(text)
    except json.JSONDecodeError:
        return None
    return answer if isinstance(answer, dict) else None


async def evaluate(output: Path, settings: Settings) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parent / "general_repos" / "notices"
    repo = output / "repository"
    original = create_copy(Policy(source), repo)
    config = settings.model_copy(update={
        "state_dir": output / "state", "edit_mode": "direct", "worker_enabled": True,
        "worker_max_concurrency": 3, "memory_enabled": False, "memory_auto_extract": False,
    })
    runtime = Runtime(repo, config, permission="read-only", allow_shell=False)
    started = time.monotonic()
    try:
        response = await runtime.run(GOAL, original_user_text=GOAL)
        answer = parse_answer(response.text)
        task = runtime.session.task
        events = runtime.store.events(runtime.session.session_id)
        workspace_unchanged = manifest(runtime.policy) == original
        correct_answer = answer is not None and answer == EXPECTED and answer["chat_result"]["notify"] is True
        report = {
            "task_id": "readonly_notice_question", "goal": GOAL, "model": settings.model,
            "status": response.status, "success": response.status == "completed" and correct_answer and workspace_unchanged,
            "correct_answer": correct_answer, "workspace_unchanged": workspace_unchanged,
            "expected": EXPECTED, "answer": answer, "response": response.text,
            "latency_seconds": round(time.monotonic() - started, 3),
            "model_calls": task.model_calls, "tool_calls": task.tool_calls,
            "tokens": task.tokens if task.usage_known else None,
            "reported_turn_tokens": sum(event["data"].get("tokens", 0) or 0 for event in events
                                        if event["kind"] == "ModelCompleted"),
            "worker_started": sum(event["kind"] == "WorkerStarted" for event in events),
            "files_read": sorted({event["data"]["path"] for event in events if event["kind"] == "EvidenceFound"}),
        }
    finally:
        await runtime.close()
    (output / "record.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    settings = Settings.load()
    settings.require_model()
    run = asyncio.run(evaluate(args.output.resolve(), settings))
    print(json.dumps({key: run[key] for key in ("task_id", "success", "latency_seconds", "tokens")}, indent=2))


if __name__ == "__main__":
    main()
