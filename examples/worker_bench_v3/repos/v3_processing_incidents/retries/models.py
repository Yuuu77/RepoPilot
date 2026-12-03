from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class RetryPolicy:
    base_delay: int
    max_delay: int
    max_attempts: int

    def __post_init__(self):
        if not 0 < self.base_delay <= self.max_delay or self.max_attempts < 1:
            raise ValueError("Invalid retry policy.")


@dataclass(frozen=True)
class Attempt:
    job_id: str
    attempt_no: int
    reported_at: int
    outcome: Literal["success", "permanent", "transient"]

    def __post_init__(self):
        if self.attempt_no < 1:
            raise ValueError("Attempt numbers begin at 1.")


@dataclass(frozen=True)
class PlannedRetry:
    job_id: str
    due_at: int
