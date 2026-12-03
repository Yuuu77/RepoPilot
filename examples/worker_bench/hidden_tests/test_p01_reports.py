import pytest

from activity.report import ActivityRow, Event, summarize_activity
from activity.windows import split_minutes
from quota.blocks import billing_blocks
from quota.report import QuotaRow, Usage, summarize_quota
from sla.clock import business_minutes
from sla.report import SlaRow, Ticket, summarize_sla


def test_clipped_partial_buckets_and_empty_intersection():
    assert split_minutes(-2, 12, 3, 11, 3) == [(3, 3), (6, 3), (9, 2)]
    assert split_minutes(11, 15, 3, 11, 3) == []


def test_duplicate_activity_contributes_and_services_are_independent():
    rows = [Event("B", 4, 7), Event(" A ", 3, 8), Event("A", 3, 8)]
    assert summarize_activity(iter(rows), 3, 9, 4) == [
        ActivityRow(3, "A", 8), ActivityRow(3, "B", 3), ActivityRow(7, "A", 2),
    ]


@pytest.mark.parametrize("windows", [[(3, 8), (0, 4), (4, 6)], [(4, 6), (3, 8), (0, 4)]])
def test_business_windows_are_merged_after_clipping(windows):
    assert business_minutes(2, 7, iter(windows)) == 5


def test_sla_closes_at_now_and_counts_exact_limit():
    tickets = [Ticket("Z", 4, 12, 3), Ticket("A", 2, None, 7), Ticket("F", 10, None, 1)]
    assert summarize_sla(tickets, [(0, 20)], 7) == [SlaRow("A", 5, False), SlaRow("Z", 3, True)]


@pytest.mark.parametrize("size, expected", [(0, 0), (8, 1), (9, 2), (16, 2), (17, 3)])
def test_block_boundaries(size, expected):
    assert billing_blocks(size, 8) == expected


def test_quota_groups_before_rounding_and_allows_an_exact_limit():
    rows = [Usage("B", 6), Usage(" A ", 1), Usage("A", 8), Usage("B", 2), Usage("C", 20)]
    assert summarize_quota(rows, {"B": 1, "A": 1}, 8) == [
        QuotaRow("A", 2, True), QuotaRow("B", 1, False), QuotaRow("C", 3, False),
    ]


@pytest.mark.parametrize("action", [
    lambda: summarize_activity([Event("A", 2, 1)], 0, 9, 4),
    lambda: business_minutes(0, 2, [(3, 2)]),
    lambda: summarize_quota([Usage("A", -1)], {}, 4),
])
def test_invalid_inputs_still_fail(action):
    with pytest.raises(ValueError):
        action()
