"""Evaluate production Markdown memory recall against RepoPilot's labeled fixtures."""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import Counter
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from repopilot.config import Settings
from repopilot.core.llm import OpenAIProvider
from repopilot.evaluation.memory_metrics import percentile
from repopilot.evaluation.memory_runner import seed_memories, write_json
from repopilot.evaluation.rag_rerank_eval import (
    DATASETS, MEMORY_CHARS, MEMORY_K, QUERY_BATCH_SIZE, MemoryCase, assemble,
    evidence_scores, fingerprint, fixture_directory, load_memory_cases, memory_corpus_path,
    run_batches,
)
from repopilot.memory.models import repository_id
from repopilot.memory.store import MemoryStore
from repopilot.storage.database import SessionStore


HISTORICAL_ARMS = ("bm25", "dense", "hybrid", "hybrid_rerank")
PAIR_FIELDS = ("fixture_sha256", "base_corpus_sha256", "corpus_records", "max_chars", "visible_records")


def historical_comparison(path: Path, data: dict) -> dict:
    old = json.loads(path.read_text(encoding="utf-8"))
    if old.get("top_k") != data["top_k"] or any(
        old.get("setup", {}).get(key) != data["setup"][key] for key in PAIR_FIELDS
    ):
        raise ValueError("Historical report has a different fixture or output budget.")
    labels = {row["id"]: (row["query"], row["repo"], row["gold"], row["forbidden"])
              for row in data["cases"]}
    old_labels = {row["id"]: (row["query"], row["repo"], row["gold"], row["forbidden"])
                  for row in old["cases"]}
    if labels != old_labels or len(old["cases"]) != len(data["cases"]):
        raise ValueError("Historical report has different query labels.")
    return {"source": path.as_posix(), "metrics": {
        arm: old["metrics"][arm] for arm in HISTORICAL_ARMS if arm in old["metrics"]
    }}


async def evaluate(root: Path, settings: Settings, dataset: str, *, model: str, timeout_seconds: float,
                   historical: Path | None = None, top_k: int = MEMORY_K) -> dict:
    from repopilot.memory.markdown_retriever import MarkdownMemoryRetriever
    from repopilot.memory.markdown_store import MarkdownMemoryStore

    fixture = fixture_directory(root, dataset) / "memory.json"
    corpus_path = memory_corpus_path(root, dataset)
    corpus, cases = load_memory_cases(corpus_path, fixture)
    with TemporaryDirectory(prefix="repopilot-markdown-memory-") as folder:
        base = Path(folder)
        database = SessionStore(base / "state")
        try:
            repos = {name: repository_id(base / name) for name in ("primary", "foreign")}
            ids = seed_memories(MemoryStore(database.db), corpus, repos)
            aliases = {value: key for key, value in ids.items()}
            store = MarkdownMemoryStore(database.db, base / "state" / "memory")
            visible = {repo: {aliases[item.id] for item in store.visible(rid)} for repo, rid in repos.items()}
            for repo, records in visible.items():
                expected = {item.alias for item in corpus if item.status == "active"
                            and (item.scope == "global" or item.repo == repo)}
                if records != expected:
                    raise ValueError(f"Markdown fixture visibility differs in {repo}.")
            setup = {
                "dataset": dataset, "corpus_records": len(corpus),
                "states": dict(Counter(item.status for item in corpus)),
                "fixture_sha256": fingerprint(fixture), "base_corpus_sha256": fingerprint(corpus_path),
                "max_chars": MEMORY_CHARS, "visible_records": {repo: len(items) for repo, items in visible.items()},
                "selector_model": model or settings.model, "selector_timeout_seconds": timeout_seconds,
                "selector_enable_thinking": settings.memory_selector_enable_thinking,
                "query_batch_size": QUERY_BATCH_SIZE,
            }
            history = historical_comparison(historical, {
                "top_k": top_k, "setup": setup, "cases": [case.model_dump() for case in cases],
            }) if historical is not None else None
            provider = OpenAIProvider(settings)
            retriever = MarkdownMemoryRetriever(
                store, provider, model=model, timeout_seconds=timeout_seconds,
                enable_thinking=settings.memory_selector_enable_thinking,
            )

            async def run(case: MemoryCase) -> dict:
                started = time.perf_counter()
                result = await retriever.retrieve_with_metadata(
                    case.query, repos[case.repo], top_k=top_k, max_chars=MEMORY_CHARS,
                )
                elapsed_ms = (time.perf_counter() - started) * 1000
                gold = set(case.gold)
                returned = [aliases[record.id] for record in result.records]
                chosen = set(returned)
                arm = {
                    "returned": returned,
                    "scores": {
                        **evidence_scores([{alias} & gold for alias in returned], gold,
                                          top_k, mrr_cutoff=top_k),
                        "false_recall": int(bool(returned)) if not gold else None,
                        "out_of_scope": len(chosen - visible[case.repo]),
                        "forbidden": len(chosen & set(case.forbidden)),
                    },
                }
                return {**case.model_dump(), "mode": result.mode, "degraded": result.degraded,
                        "model_called": result.model_called, "catalog_size": result.catalog_size,
                        "gold_in_catalog": sorted(gold & {aliases[item] for item in result.catalog_ids}),
                        "gold_before_loading": sorted(gold & {aliases[item] for item in result.ranked_ids}),
                        "selector_ms": result.selector_ms, "elapsed_ms": elapsed_ms, "tokens": result.tokens,
                        "arms": {"markdown_runtime": arm,
                                 "markdown_llm": {"error": result.degraded} if result.degraded else arm}}

            try:
                rows = await run_batches(cases, run, "Markdown Memory")
            finally:
                await provider.close()
        finally:
            database.close()

    data = assemble(rows, top_k, metric="recall", pairs=[])
    data["setup"] = setup
    if history is not None:
        data["historical_comparison"] = history
    calls = [row for row in rows if row["model_called"]]
    successful = [row for row in calls if not row["degraded"]]
    tokens = [row["tokens"] for row in successful if row["tokens"] is not None]
    data["runtime"] = {
        "model_calls": len(calls), "selector_failures": len(calls) - len(successful),
        "fallback_queries": sum(row["mode"] == "markdown_keyword" for row in rows),
        "degraded_reasons": dict(Counter(row["degraded"] for row in rows if row["degraded"])),
        "selector_p95_ms": percentile([row["selector_ms"] for row in successful], 95),
        "selector_attempt_p95_ms": percentile([row["selector_ms"] for row in calls], 95),
        "retrieval_p95_ms": percentile([row["elapsed_ms"] for row in rows], 95),
        "average_selector_tokens": mean(tokens) if tokens else None,
        "selector_usage_known_queries": len(tokens),
        "catalog_entries": {repo: len(items) for repo, items in visible.items()},
    }
    return data


def render_report(data: dict) -> str:
    top_k = data["top_k"]

    def display(value, places: int = 1, *, percent: bool = False) -> str:
        if value is None:
            return "—"
        return f"{value:.{places}%}" if percent else f"{value:.{places}f}"

    def quality_row(name: str, metrics: dict) -> str:
        negative_count = metrics.get("false_recall_denominator", 0)
        negative = f"{metrics['false_recall_count']}/{negative_count}" if negative_count else "—"
        return (f"| {name} | {metrics['available']}/{data['queries']} | "
                f"{display(metrics.get('recall'), percent=True)} | "
                f"{display(metrics.get('hit1'), percent=True)} | "
                f"{display(metrics.get(f'mrr{top_k}'), 3)} | {negative} |")

    runtime = data["runtime"]
    setup = data["setup"]
    positives = sum(bool(case["gold"]) for case in data["cases"])
    thinking = {None: "服务默认", False: "关闭", True: "开启"}[setup.get("selector_enable_thinking")]
    catalog_size = max((case["catalog_size"] for case in data["cases"]), default=0)
    lines = [
        "# RepoPilot Markdown 记忆评测", "",
        f"在 {setup['dataset']} 合成基准上实测，使用 {setup['corpus_records']} 条记忆和 "
        f"{data['queries']} 道查询，其中 {positives} 道有答案。运行真实 Markdown 存储和 LLM 选择器，"
        f"使用 {setup['selector_model']}，思考模式{thinking}，并发 {setup['query_batch_size']}。"
        f"每次最多提供 {catalog_size} 条摘要，最多注入 {data['top_k']} 条、{setup['max_chars']} 字符。", "",
        f"| 方案 | 有效查询 | Recall@{top_k} | Hit@1 | MRR@{top_k} | 无答案误召回 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        quality_row("Markdown + LLM 选择", data["metrics"]["markdown_llm"]),
        quality_row("Markdown 实际运行，含降级", data["metrics"]["markdown_runtime"]),
    ]
    history = data.get("historical_comparison")
    if history:
        lines.extend(quality_row(f"历史 {name}", metrics) for name, metrics in history["metrics"].items())
        lines.extend(["", "表中历史成绩使用相同的语料、题目和注入预算，来自较早的一次运行。"
                      "选择器延迟和原重排阶段延迟覆盖不同步骤。"])
    lines.extend([
        "", f"LLM 实际调用 {runtime['model_calls']} 次，失败 {runtime['selector_failures']} 次，"
        f"关键词降级 {runtime['fallback_queries']} 次。成功选择 P95 为 "
        f"{display(runtime['selector_p95_ms'])} 毫秒，含失败的选择尝试 P95 为 "
        f"{display(runtime['selector_attempt_p95_ms'])} 毫秒，完整召回 P95 为 "
        f"{display(runtime['retrieval_p95_ms'])} 毫秒。", "",
        "评测语料和标注来自合成用例。完整数据包含每道题的返回条目、作用域与旧版本检查、耗时和降级原因。",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="expanded")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--historical", type=Path, help="Prior Memory results for a matched-fixture comparison.")
    parser.add_argument("--model", help="Override only the Markdown selection model.")
    parser.add_argument("--timeout", type=float, help="Override the per-selection timeout in seconds.")
    parser.add_argument("--top-k", type=int, choices=range(1, 11), default=MEMORY_K,
                        metavar="K", help="Maximum injected memories and Recall/MRR cutoff (default: 4).")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    root = Path.cwd().resolve()
    if args.validate_only:
        path = fixture_directory(root, args.dataset) / "memory.json"
        corpus, cases = load_memory_cases(memory_corpus_path(root, args.dataset), path)
        print(f"Validated {len(cases)} queries across {len(corpus)} synthetic records.")
        return
    if args.output is None:
        parser.error("--output is required for a live evaluation")
    if args.output.exists():
        parser.error("--output must be a new directory")
    settings = Settings.load(root)
    settings.require_model()
    model = args.model or settings.memory_selector_model or settings.model
    timeout = args.timeout if args.timeout is not None else settings.memory_selector_timeout_seconds
    if not 0 < timeout <= 180:
        parser.error("--timeout must be >0 and <=180 seconds")
    data = asyncio.run(evaluate(root, settings, args.dataset, model=model, timeout_seconds=timeout,
                                historical=args.historical, top_k=args.top_k))
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "memory_results.json", data)
    report = render_report(data)
    (args.output / "report.md").write_text(report, encoding="utf-8")
    quality = data["metrics"]["markdown_llm"]
    print(f"Evaluated {quality['available']}/{data['queries']} queries with the Markdown LLM selector. "
          f"Results: {args.output}")
    if not quality["available"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
