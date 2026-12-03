"""Write-time consolidation, including the real pytest/unittest cross-key case.

The model is scripted: network behavior and real LLM semantic quality are not
claimed by these deterministic integration tests.
"""
from __future__ import annotations

import asyncio
import json

import pytest
from rich.console import Console

from repopilot.cli.commands import dispatch
from repopilot.cli.renderer import Renderer
from repopilot.core.models import ModelReply
from repopilot.memory.consolidator import parse_classification
from repopilot.memory.models import repository_id


def cmd(runtime, command):
    return asyncio.run(dispatch(command, runtime, Renderer(Console(force_terminal=False))))


@pytest.fixture(autouse=True)
def bm25_stub(monkeypatch):
    # Tests relation logic and CLI wiring, not rank_bm25 itself.
    class BM25:
        def __init__(self, corpus): self.corpus = corpus
        def get_scores(self, terms):
            return [sum(1 for term in terms if term in tokens) for tokens in self.corpus]
    monkeypatch.setattr("repopilot.memory.retriever.BM25Plus", BM25)


def reply(*rows):
    return ModelReply(text=json.dumps({"relations": [
        {"memory_id": memory_id, "relation": relation} for memory_id, relation in rows
    ]}))


def test_conflict_across_keys_latest_wins_and_old_note_disappears(runtime_factory):
    runtime = runtime_factory()
    cmd(runtime, "/remember project testing-framework | 项目现在统一使用 unittest 编写单元测试")
    old = runtime.memory_store.visible(runtime.memory_repo_id)[0]
    runtime.session.task.recalled_memory_ids = [old.id]
    runtime.provider.replies.append(reply((old.id, "conflict")))

    cmd(runtime, "/remember project test_framework | 以后所有测试都使用 pytest")
    active = runtime.memory_store.visible(runtime.memory_repo_id)
    assert len(active) == 1 and "pytest" in active[0].content
    assert active[0].key == "test_framework"
    assert runtime.memory_store.get_visible(old.id, runtime.memory_repo_id).status == "superseded"
    assert old.id not in runtime.recalled_memory_note()
    assert runtime.session.task.recalled_memory_ids == []
    # Exactly one consolidation provider request, no agent tools.
    assert len(runtime.provider.requests) == 1
    assert runtime.provider.requests[0][1] == []


def test_approve_extracted_candidate_supersedes_conflicting_old(runtime_factory):
    runtime = runtime_factory()
    old = runtime.memory_store.add(scope="project", repo_id=runtime.memory_repo_id,
                                   kind="project", key="testing-framework",
                                   content="The project uses unittest for unit tests")
    new = runtime.memory_store.add(scope="project", repo_id=runtime.memory_repo_id,
                                   kind="project", key="test_framework",
                                   content="All unit tests use pytest", source="model_extracted",
                                   status="candidate")
    runtime.provider.replies.append(reply((old.id, "update")))
    cmd(runtime, "/memory approve " + new.id)
    assert runtime.memory_store.get_visible(new.id, runtime.memory_repo_id).status == "active"
    assert runtime.memory_store.get_visible(old.id, runtime.memory_repo_id).status == "superseded"
    assert [r.id for r in runtime.memory_store.visible(runtime.memory_repo_id)] == [new.id]


def test_unrelated_or_complementary_memory_survives(runtime_factory):
    runtime = runtime_factory()
    old = runtime.memory_store.add(scope="project", repo_id=runtime.memory_repo_id,
                                   kind="project", key="testing-folder",
                                   content="Put pytest tests in tests/ directory")
    runtime.provider.replies.append(reply((old.id, "related")))
    cmd(runtime, "/remember project testing-style | Run pytest with fixtures")
    assert {r.key for r in runtime.memory_store.visible(runtime.memory_repo_id)} == {
        "testing-folder", "testing-style"}


def test_malformed_model_classification_does_not_erase_existing(runtime_factory):
    runtime = runtime_factory()
    old = runtime.memory_store.add(scope="project", repo_id=runtime.memory_repo_id,
                                   kind="project", key="testing-framework",
                                   content="use unittest for tests")
    runtime.provider.replies.append(ModelReply(text="I think they conflict"))
    cmd(runtime, "/remember project test_framework | use pytest for tests")
    # Human explicit write is saved; if model fails, old data is not discarded.
    assert len(runtime.memory_store.visible(runtime.memory_repo_id)) == 2
    assert runtime.memory_store.get_visible(old.id, runtime.memory_repo_id).status == "active"


def test_model_cannot_supersede_foreign_project_or_global(runtime_factory):
    runtime = runtime_factory()
    foreign = runtime.memory_store.add(scope="project",
                                       repo_id=repository_id(runtime.policy.root.parent / "foreign"),
                                       kind="project", key="testing-framework",
                                       content="use unittest for tests")
    global_rule = runtime.memory_store.add(scope="global", repo_id=None,
                                           kind="user", key="testing-framework",
                                           content="always use unittest for tests")
    # There are no same-scope project records, so NO model call should occur.
    cmd(runtime, "/remember project test_framework | use pytest for tests")
    assert runtime.provider.requests == []
    assert runtime.memory_store.get_visible(foreign.id, runtime.memory_repo_id) is None
    assert runtime.memory_store.get_visible(global_rule.id, runtime.memory_repo_id).status == "active"
    # Direct store layer refuses cross-scope modification even if LLM lied.
    with pytest.raises(ValueError, match="out-of-scope"):
        runtime.memory_store.add(scope="project", repo_id=runtime.memory_repo_id,
                                 kind="project", key="new-rule", content="use pytest for all tests",
                                 supersede_ids=[global_rule.id])


def test_model_unknown_memory_id_fails_closed(runtime_factory):
    runtime = runtime_factory()
    old = runtime.memory_store.add(scope="project", repo_id=runtime.memory_repo_id,
                                   kind="project", key="testing-framework",
                                   content="use unittest for tests")
    runtime.provider.replies.append(reply(("mem_unknown", "conflict")))
    cmd(runtime, "/remember project test_framework | use pytest for tests")
    assert runtime.memory_store.get_visible(old.id, runtime.memory_repo_id).status == "active"


def test_same_key_update_remains_atomic_without_classifier(runtime_factory):
    runtime = runtime_factory()
    first = runtime.memory_store.add(scope="project", repo_id=runtime.memory_repo_id,
                                     kind="project", key="testing-framework",
                                     content="use unittest")
    cmd(runtime, "/remember project testing-framework | use pytest")
    assert runtime.provider.requests == []
    assert runtime.memory_store.get_visible(first.id, runtime.memory_repo_id).status == "superseded"


def test_can_disable_consolidation(runtime_factory):
    runtime = runtime_factory()
    runtime.settings.memory_consolidation_enabled = False
    runtime.memory_store.add(scope="project", repo_id=runtime.memory_repo_id,
                             kind="project", key="testing-framework",
                             content="use unittest for tests")
    cmd(runtime, "/remember project test_framework | use pytest for tests")
    assert runtime.provider.requests == []
    assert len(runtime.memory_store.visible(runtime.memory_repo_id)) == 2


def test_output_validator_rejects_repeated_invented_or_missing_ids():
    with pytest.raises(ValueError):
        parse_classification('{"relations":[{"memory_id":"mem_a","relation":"conflict"},'
                             '{"memory_id":"mem_a","relation":"conflict"}]}', {"mem_a"})
    with pytest.raises(ValueError):
        parse_classification('{"relations":[{"memory_id":"mem_wrong","relation":"conflict"}]}',
                             {"mem_a"})
    with pytest.raises(ValueError):
        parse_classification('{"relations":[]}', {"mem_a"})
    assert parse_classification('{"relations":[{"memory_id":"mem_a","relation":"related"}]}',
                                {"mem_a"}).relations[0].relation == "related"


def test_cross_key_consolidation_removes_old_chroma_vector(runtime_factory, tmp_path):
    from repopilot.memory.vector_index import MemoryVectorIndex
    from test_memory_hybrid import FakeCollection, embed

    runtime = runtime_factory(legacy_memory=True)
    collection = FakeCollection()
    vector_index = MemoryVectorIndex(
        tmp_path / "state", "fake-embedding-v1", embed,
        collection_factory=lambda: collection,
    )
    runtime.memory_retriever.vector_index = vector_index
    old = runtime.memory_store.add(scope="project", repo_id=runtime.memory_repo_id,
                                   kind="project", key="testing-framework",
                                   content="use unittest for tests")
    asyncio.run(runtime.sync_memory_vectors())
    assert old.id in collection.items

    runtime.provider.replies.append(reply((old.id, "conflict")))
    cmd(runtime, "/remember project test_framework | use pytest for tests")
    current = runtime.memory_store.visible(runtime.memory_repo_id)
    assert len(current) == 1
    assert old.id not in collection.items
    assert current[0].id in collection.items
    assert old.id not in {r.id for r in asyncio.run(runtime.memory_retriever.retrieve_hybrid(
        "tests", runtime.memory_repo_id))}
