import asyncio
from unittest.mock import Mock

from repopilot.evaluation.metrics import retrieval_metrics
from repopilot.rag.chunker import chunk_file
from repopilot.rag.retriever import CodeIndex, rrf


def test_ast_symbols_and_lines():
    source = "class Login:\n    def check(self, token):\n        return token\n"
    chunks = chunk_file("auth.py", source, "version")
    method = next(c for c in chunks if c.symbol == "Login.check")
    assert (method.start_line, method.end_line) == (2, 3)
    assert "return token" in method.content


def test_broken_source_and_markdown_chunking():
    assert chunk_file("broken.py", "def broken(\n", "v")[0].kind == "module"
    chunks = chunk_file("README.md", "# Intro\nText\n# API\nAuth", "v")
    assert [c.start_line for c in chunks] == [1, 3]


def test_bm25_sources_and_staleness(runtime_factory):
    runtime = runtime_factory()

    async def check():
        built = await runtime.index.build()
        assert built["mode"] == "bm25" and built["degraded"]
        result = await runtime.index.search("add")
        assert result["results"][0]["path"] == "app.py"
        assert result["results"][0]["start_line"] == 1
        (runtime.policy.root / "app.py").write_text("changed")
        assert runtime.index.stale
        assert (await runtime.index.search("add"))["results"] == []
    asyncio.run(check())


def test_embedding_failure_degrades_explicitly(runtime_factory):
    runtime = runtime_factory()

    async def fail(texts):
        raise RuntimeError("offline")
    runtime.index.embedding_model, runtime.index.embedder = "test", fail
    built = asyncio.run(runtime.index.build())
    assert built["mode"] == "bm25"
    assert "Embedding unavailable" in built["degraded"]


def test_code_index_respects_embedding_batch_limit(runtime_factory, monkeypatch):
    runtime = runtime_factory()
    sections = [f"# Section {number}\nSample documentation.\n" for number in range(33)]
    (runtime.policy.root / "reference.md").write_text("".join(sections), encoding="utf-8")
    collection = Mock()
    monkeypatch.setattr(runtime.index, "collection", lambda name: collection)
    batch_sizes = []

    async def embeddings(texts):
        batch_sizes.append(len(texts))
        if len(texts) > 20:
            raise ValueError("Provider batch limit exceeded.")
        return [[1.0, 0.1] for _ in texts]

    runtime.index.embedding_model, runtime.index.embedder = "batch-limited", embeddings
    built = asyncio.run(runtime.index.build())

    assert built["mode"] == "hybrid" and not built["degraded"]
    assert len(batch_sizes) > 1
    assert sum(len(call.kwargs["ids"]) for call in collection.upsert.call_args_list) == built["chunks"]


def test_dense_chroma_and_hybrid(runtime_factory):
    runtime = runtime_factory()

    async def embeddings(texts):
        return [[1.0, 0.1] if "add" in text else [0.1, 1.0] for text in texts]
    runtime.index.embedding_model, runtime.index.embedder = "explicit-test-vectors", embeddings

    async def check():
        assert (await runtime.index.build())["mode"] == "hybrid"
        result = await runtime.index.search("add")
        assert result["mode"] == "hybrid" and not result["degraded"]
        assert result["results"][0]["path"] == "app.py"
    asyncio.run(check())


def test_repo_indices_are_isolated(runtime_factory, tmp_path):
    from repopilot.core.permissions import Policy
    runtime = runtime_factory()
    other = tmp_path / "other"
    other.mkdir()
    second = CodeIndex(Policy(other), runtime.settings.state_dir)
    assert second.directory != runtime.index.directory


def test_rrf_and_metrics():
    assert rrf([[1, 2], [2, 3]])[0][0] == 2
    metrics = retrieval_metrics(["irrelevant", "auth.py", "auth.py"], {"auth.py", "api.py"})
    assert metrics["recall_at_5"] == 0.5 and metrics["mrr_at_10"] == 0.5
