"""Deterministic, ID-grounded evaluation metrics for long-term Memory RAG.

Positive retrieval queries and no-answer queries are scored separately.  A
missing embedding backend is NOT silently counted as Dense/Hybrid success.
"""
from __future__ import annotations

import math
import statistics
from typing import Any


def retrieval_scores(retrieved_ids: list[str], gold_ids: set[str], *, k: int = 4) -> dict[str, float | int | None]:
    if k < 1:
        raise ValueError("k must be >= 1")
    top = list(dict.fromkeys(retrieved_ids))[:k]
    if not gold_ids:
        return {"recall_at_k": None, "precision_at_k": None, "hit_at_k": None,
                "mrr_at_k": None, "ndcg_at_k": None,
                "false_recall": int(bool(top))}
    hits = set(top) & gold_ids
    first = next((i for i, mid in enumerate(top, 1) if mid in gold_ids), None)
    dcg = sum(1.0 / math.log2(i + 1) for i, mid in enumerate(top, 1) if mid in gold_ids)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, len(gold_ids)) + 1))
    return {"recall_at_k": len(hits) / len(gold_ids),
            "precision_at_k": len(hits) / k,  # fixed-K denominator
            "hit_at_k": int(first is not None),
            "mrr_at_k": 1.0 / first if first is not None else 0.0,
            "ndcg_at_k": dcg / idcg,
            "false_recall": None}


def _mean(items: list[float | int | None]) -> float | None:
    nums = [float(x) for x in items if x is not None]
    return statistics.mean(nums) if nums else None


def percentile(values: list[float], pct: float) -> float | None:
    """Linear interpolation, valid even with 1 or 2 samples."""
    if not values:
        return None
    ordered = sorted(values)
    point = (len(ordered) - 1) * pct / 100
    lo, hi = math.floor(point), math.ceil(point)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (point - lo)


def summarize_retrieval(records: list[dict[str, Any]], *, k: int = 4) -> dict[str, Any]:
    """Never add degraded/unavailable observations to a strategy's quality mean."""
    summary: dict[str, Any] = {}
    for strategy in ("bm25", "dense", "hybrid"):
        rows = [r for r in records if r["strategy"] == strategy]
        valid = [r for r in rows if r["available"]]
        positive = [r for r in valid if r["gold_ids"]]
        negatives = [r for r in valid if not r["gold_ids"]]
        elapsed = [r["latency_ms"] for r in valid]
        summary[strategy] = {
            "queries": len(rows), "available_queries": len(valid),
            "unavailable_queries": len(rows) - len(valid),
            "positive_queries": len(positive), "no_answer_queries": len(negatives),
            f"recall_at_{k}": _mean([r["metrics"]["recall_at_k"] for r in positive]),
            f"precision_at_{k}": _mean([r["metrics"]["precision_at_k"] for r in positive]),
            f"hit_at_{k}": _mean([r["metrics"]["hit_at_k"] for r in positive]),
            f"mrr_at_{k}": _mean([r["metrics"]["mrr_at_k"] for r in positive]),
            f"ndcg_at_{k}": _mean([r["metrics"]["ndcg_at_k"] for r in positive]),
            "false_recall_rate": _mean([r["metrics"]["false_recall"] for r in negatives]),
            "scope_leakage_count": sum(r["scope_leakage_count"] for r in valid),
            "stale_recall_count": sum(r["stale_recall_count"] for r in valid),
            "latency_p50_ms": percentile(elapsed, 50),
            "latency_p95_ms": percentile(elapsed, 95),
            "latency_mean_ms": _mean(elapsed),
            "degraded_count": sum(bool(r.get("degraded")) for r in rows),
            "error_count": sum(bool(r.get("error")) for r in rows),
        }
    return summary


def summarize_retrieval_categories(records: list[dict[str, Any]], *, k: int = 4) -> dict[str, Any]:
    """Break down the fixed test categories; do not hide hard negative cases."""
    groups: dict[str, Any] = {}
    for category in sorted({r["category"] for r in records}):
        groups[category] = {}
        for strategy in ("bm25", "dense", "hybrid"):
            rows = [r for r in records if r["category"] == category and r["strategy"] == strategy]
            available = [r for r in rows if r["available"]]
            positives = [r for r in available if r["gold_ids"]]
            negatives = [r for r in available if not r["gold_ids"]]
            groups[category][strategy] = {
                "queries": len(rows), "available": len(available),
                f"recall_at_{k}": _mean([r["metrics"]["recall_at_k"] for r in positives]),
                f"hit_at_{k}": _mean([r["metrics"]["hit_at_k"] for r in positives]),
                "false_recall_rate": _mean([r["metrics"]["false_recall"] for r in negatives]),
                "scope_leakage_count": sum(r["scope_leakage_count"] for r in available),
                "stale_recall_count": sum(r["stale_recall_count"] for r in available),
            }
    return groups


def retrieval_failure_cases(records: list[dict[str, Any]], *, limit: int = 40) -> list[dict[str, Any]]:
    """Human-auditable hard cases, not made-up relevance judgments."""
    failures = []
    for row in records:
        if not row["available"]:
            continue
        metric = row["metrics"]
        if row["gold_ids"] and metric["recall_at_k"] < 1:
            reason = "missing_gold"
        elif not row["gold_ids"] and metric["false_recall"]:
            reason = "false_recall"
        elif row["scope_leakage_count"]:
            reason = "scope_leakage"
        elif row["stale_recall_count"]:
            reason = "stale_recall"
        else:
            continue
        failures.append({"query_id": row["query_id"], "category": row["category"],
                         "strategy": row["strategy"], "reason": reason,
                         "gold_aliases": row["gold_aliases"],
                         "retrieved_keys": row["retrieved_keys"],
                         "query": row["query"]})
    return failures[:limit]


def classification_scores(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Consolidation binary conflict F1 and false supersede over should-keep cases."""
    valid = [r for r in records if r.get("available")]
    tp = sum(r["expected_relation"] == "conflict" and r["predicted_relation"] == "conflict" for r in valid)
    fp = sum(r["expected_relation"] != "conflict" and r["predicted_relation"] == "conflict" for r in valid)
    fn = sum(r["expected_relation"] == "conflict" and r["predicted_relation"] != "conflict" for r in valid)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    keep = [r for r in valid if r["expected_relation"] in {"related", "unrelated"}]
    return {"cases": len(records), "evaluated_cases": len(valid),
            "unavailable_cases": len(records) - len(valid),
            "relation_accuracy": _mean([int(r["predicted_relation"] == r["expected_relation"]) for r in valid]),
            "conflict_precision": prec if valid else None,
            "conflict_recall": rec if valid else None,
            "conflict_f1": 2 * prec * rec / (prec + rec) if prec + rec else (0.0 if valid else None),
            "false_supersede_rate": _mean([int(r["superseded_old"]) for r in keep]),
            "stale_recall_count": sum(r.get("stale_recall_count", 0) for r in valid),
            "latency_p50_ms": percentile([r["latency_ms"] for r in valid], 50),
            "latency_p95_ms": percentile([r["latency_ms"] for r in valid], 95)}


def summarize_agent(records: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for strategy in ("none", "bm25", "dense", "hybrid"):
        rows = [r for r in records if r["strategy"] == strategy]
        valid = [r for r in rows if r["available"]]
        times = [r["latency_ms"] for r in valid]
        output[strategy] = {"tasks": len(rows), "available_tasks": len(valid),
            "unavailable_tasks": len(rows) - len(valid),
            "task_success_rate": _mean([int(r["success"]) for r in valid]),
            "memory_recall_hit_rate": _mean([int(r["memory_hit"]) for r in valid]) if strategy != "none" else None,
            "mean_tool_calls": _mean([r["tool_calls"] for r in valid]),
            "mean_tokens": _mean([r["tokens"] for r in valid]),
            "latency_p50_ms": percentile(times, 50), "latency_p95_ms": percentile(times, 95)}
    return output
