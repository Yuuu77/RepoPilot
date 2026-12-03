from .models import RetryPolicy


def retry_delay(attempt_no: int, policy: RetryPolicy) -> int:
    """Compute a delay in seconds for a transient failure."""
    if attempt_no < 1:
        raise ValueError("Attempt numbers begin at 1.")
    multiplier = 1 << min(attempt_no, policy.max_delay.bit_length())
    return min(policy.max_delay, policy.base_delay * multiplier)
