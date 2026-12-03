from datetime import date

from exports.models import Row
from exports.paging import export_page
from inventory.models import Allocation, Line, Lot, Order, Reservation
from inventory.reservations import reserve_orders
from retries.models import Attempt, PlannedRetry, RetryPolicy
from retries.scheduler import collect_due


def test_rejected_bundle_does_not_reserve_stock():
    today = date(2025, 2, 2)
    lots = [Lot("L-01", "cup", 3, today, date(2025, 2, 3))]
    orders = [
        Order("bundle", (Line("cup", 2), Line("spoon", 1))),
        Order("single", (Line("cup", 3),)),
    ]
    assert reserve_orders(orders, lots, today) == [
        Reservation("bundle", False),
        Reservation("single", True, (Allocation("L-01", 3),)),
    ]


def test_first_transient_failure_is_due_at_the_base_delay():
    policy = RetryPolicy(base_delay=5, max_delay=32, max_attempts=4)
    assert collect_due([Attempt("job", 1, 100, "transient")], 105, policy) == [
        PlannedRetry("job", 105),
    ]


def test_export_resumes_inside_same_timestamp():
    rows = [Row("b", 100), Row("a", 100), Row("c", 101)]
    first = export_page(rows, size=1)
    assert first.rows == (rows[1],)
    assert first.next_cursor is not None
    second = export_page(rows, size=2, after=first.next_cursor)
    assert second.rows == (rows[0], rows[2])
    assert second.next_cursor is None
