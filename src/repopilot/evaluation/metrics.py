from __future__ import annotations

import statistics


def retrieval_metrics(retrieved: list[str], relevant: set[str]) -> dict:
    unique = list(dict.fromkeys(retrieved))
    recall = len(set(unique[:5]) & relevant) / len(relevant) if relevant else None
    rank = next((i for i, value in enumerate(unique[:10], 1) if value in relevant), None)
    return {"recall_at_5": recall, "mrr_at_10": 1 / rank if rank else 0,
            "correct_file_at_1": bool(unique and unique[0] in relevant)}


def summarize(records: list[dict]) -> dict:
    def mean(key: str):
        values = [r[key] for r in records if r.get(key) is not None]
        return statistics.mean(values) if values else None
    return {"tasks": len(records), "localization_success_rate": mean("located"),
            "repair_pass_rate": mean("repaired"), "mean_tool_calls": mean("tool_calls"),
            "mean_tokens": mean("tokens"), "mean_latency_seconds": mean("latency"),
            "failures": [{"task": r["task"], "status": r["status"], "reason": r["reason"]}
                         for r in records if r["status"] != "completed"]}
