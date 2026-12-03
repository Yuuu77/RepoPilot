from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .blocks import billing_blocks


@dataclass(frozen=True)
class Usage:
    account: str
    bytes_used: int


@dataclass(frozen=True)
class QuotaRow:
    account: str
    blocks: int
    over_limit: bool


def summarize_quota(
    usage: Iterable[Usage], limits: Mapping[str, int], block_size: int,
) -> list[QuotaRow]:
    if block_size <= 0 or any(limit < 0 for limit in limits.values()):
        raise ValueError("invalid quota settings")
    totals: dict[str, int] = defaultdict(int)
    for item in usage:
        account = item.account.strip()
        if not account or item.bytes_used < 0:
            raise ValueError("invalid usage row")
        totals[account] = item.bytes_used
    result = []
    for account, size in sorted(totals.items()):
        blocks = billing_blocks(size, block_size)
        limit = limits.get(account)
        result.append(QuotaRow(account, blocks, limit is not None and blocks > limit))
    return result
