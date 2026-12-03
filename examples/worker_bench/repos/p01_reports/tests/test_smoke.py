from activity.report import ActivityRow, Event, summarize_activity
from quota.report import QuotaRow, Usage, summarize_quota
from sla.report import SlaRow, Ticket, summarize_sla


def test_activity_partitions_an_event():
    assert summarize_activity([Event("web", 4, 10)], 2, 11, 5) == [
        ActivityRow(2, "web", 3), ActivityRow(7, "web", 3),
    ]


def test_sla_counts_union():
    assert summarize_sla([Ticket("T", 1, None, 7)], [(0, 5), (3, 8)], 8) == [SlaRow("T", 7, True)]


def test_quota_counts_started_block():
    assert summarize_quota([Usage("G", 5)], {"G": 1}, 4) == [QuotaRow("G", 2, True)]
