import asyncio
import json

import pytest

from repopilot.core.models import ModelReply, PatchSpec
from repopilot.storage.database import SessionStore


PATCH = {"rationale": "use addition", "changes": [{"path": "app.py", "content": "def add(a, b):\n    return a + b\n"}]}


def test_resume_approved_copy_does_not_reapply(runtime_factory):
    runtime = runtime_factory()
    patch = runtime.propose(PatchSpec(**PATCH))
    asyncio.run(runtime.approve(patch.patch_id))
    saved = runtime.store.load(runtime.session.session_id)
    assert saved.task.approved_hash == patch.patch_id
    runtime.resume_session(saved.session_id)
    result = asyncio.run(runtime.run(saved.task.goal, resume=True))
    assert result.status == "applied"
    assert not runtime.provider.requests


def test_resume_cancelled_pending_proposal_does_not_call_model(runtime_factory):
    runtime = runtime_factory()
    patch = runtime.propose(PatchSpec(**PATCH))
    runtime.session.task.status = "cancelled"
    result = asyncio.run(runtime.run("", resume=True))
    assert result.status == "approval_required" and result.patch_id == patch.patch_id
    assert not runtime.provider.requests


def test_resume_does_not_elevate_permissions(runtime_factory):
    runtime = runtime_factory(permission="trusted", trust_tests=True)
    session_id = runtime.session.session_id
    runtime.policy.mode, runtime.policy.trust_tests = "read-only", False
    runtime.resume_session(session_id)
    assert runtime.session.permission == "read-only"
    assert not runtime.policy.trust_tests


def test_compact_preserves_approval_and_archive(runtime_factory):
    runtime = runtime_factory([ModelReply(text="Current goal and constraints preserved")])
    patch = runtime.propose(PatchSpec(**PATCH))
    for i in range(30):
        runtime.session.messages.extend([{"role": "user", "content": f"question {i}"},
                                         {"role": "assistant", "content": f"answer {i}"}])
    report = asyncio.run(runtime.compact())
    assert report["before"] >= report["after"]
    assert runtime.session.task.patch.patch_id == patch.patch_id
    assert runtime.session.task.status == "approval_required"


def test_reopen_sqlite_persists_trace(runtime_factory):
    runtime = runtime_factory([ModelReply(text="hello")])
    asyncio.run(runtime.run("hi"))
    sid = runtime.session.session_id
    asyncio.run(runtime.close())
    store = SessionStore(runtime.settings.state_dir)
    assert store.load(sid).task.summary == "hello"
    assert any(e["kind"] == "TaskCompleted" for e in store.events(sid))
    store.close()
