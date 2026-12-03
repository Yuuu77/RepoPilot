from collections.abc import Iterable

from .models import Attempt, PlannedRetry, RetryPolicy
from .policy import retry_delay


def collect_due(attempts: Iterable[Attempt], now: int, policy: RetryPolicy) -> list[PlannedRetry]:
    """Compute due retries from delivery history without dispatching work."""
    latest = {}
    for attempt in attempts:
        latest[attempt.job_id] = attempt

    plan = []
    for attempt in latest.values():
        if attempt.outcome != "transient" or attempt.attempt_no > policy.max_attempts:
            continue
        due_at = attempt.reported_at + retry_delay(attempt.attempt_no, policy)
        if due_at < now:
            plan.append(PlannedRetry(attempt.job_id, due_at))
    return sorted(plan, key=lambda retry: (retry.due_at, retry.job_id))
