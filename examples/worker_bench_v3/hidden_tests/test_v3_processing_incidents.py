from datetime import date
import base64
import json

import pytest

from exports.cursor import decode_cursor, encode_cursor
from exports.models import Page, Row
from exports.paging import export_page
from inventory.lots import eligible_lots
from inventory.models import Allocation, Line, Lot, Order, Reservation
from inventory.reservations import reserve_orders
from retries.models import Attempt, PlannedRetry, RetryPolicy
from retries.policy import retry_delay
from retries.scheduler import collect_due


TODAY = date(2025, 5, 9)
YESTERDAY = date(2025, 5, 8)
TOMORROW = date(2025, 5, 10)
NEXT_WEEK = date(2025, 5, 16)
POLICY = RetryPolicy(5, 25, 4)


def test_inventory_availability_and_fefo():
    lots = [
        Lot("end-today", "book", 9, YESTERDAY, TODAY),
        Lot("not-ready", "book", 8, TOMORROW, NEXT_WEEK),
        Lot("empty", "book", 0, TODAY, TOMORROW),
        Lot("B", "book", 3, TODAY, TOMORROW),
        Lot("D", "book", 7, YESTERDAY, NEXT_WEEK),
        Lot("A", "book", 2, YESTERDAY, TOMORROW),
        Lot("other", "pencil", 5, TODAY, TOMORROW),
    ]
    assert [lot.lot_id for lot in eligible_lots(iter(lots), "book", TODAY)] == ["A", "B", "D"]
    assert reserve_orders([Order("split", (Line("book", 6),))], lots, TODAY) == [
        Reservation("split", True, (Allocation("A", 2), Allocation("B", 3), Allocation("D", 1))),
    ]


def test_inventory_does_not_leak_partially_allocated_lots():
    lots = (
        Lot("books", "book", 4, TODAY, NEXT_WEEK),
        Lot("pens", "pen", 2, TODAY, NEXT_WEEK),
    )
    orders = (
        Order("keep", (Line("book", 1),)),
        Order("reject", (Line("book", 2), Line("pen", 3))),
        Order("uses_released", (Line("pen", 2), Line("book", 1), Line("book", 2))),
        Order("out_of_stock", (Line("book", 1),)),
    )
    assert reserve_orders(iter(orders), iter(lots), TODAY) == [
        Reservation("keep", True, (Allocation("books", 1),)),
        Reservation("reject", False),
        Reservation("uses_released", True, (Allocation("pens", 2), Allocation("books", 1), Allocation("books", 2))),
        Reservation("out_of_stock", False),
    ]
    assert [lot.quantity for lot in lots] == [4, 2]


@pytest.mark.parametrize(("attempt_no", "expected"), [(1, 5), (2, 10), (3, 20), (4, 25), (10_000, 25)])
def test_exponential_delay_starts_at_base_and_caps(attempt_no, expected):
    assert retry_delay(attempt_no, POLICY) == expected


@pytest.mark.parametrize("reverse", [False, True])
def test_retry_reconstructs_latest_attempt_and_ignores_replays(reverse):
    attempts = [
        Attempt("job", 2, 110, "transient"),
        Attempt("job", 2, 105, "transient"),
        Attempt("job", 1, 103, "transient"),
        Attempt("job", 3, 200, "transient"),
        Attempt("job", 3, 201, "success"),
    ]
    if reverse:
        attempts.reverse()
    assert collect_due(iter(attempts), 114, POLICY) == []
    assert collect_due(iter(attempts), 115, POLICY) == [PlannedRetry("job", 115)]


def test_retry_omits_terminal_and_exhausted_jobs():
    attempts = [
        Attempt("success", 1, 10, "success"),
        Attempt("success", 2, 30, "transient"),
        Attempt("permanent", 2, 10, "permanent"),
        Attempt("permanent", 1, 20, "transient"),
        Attempt("exhausted", 4, 10, "transient"),
        Attempt("after_max", 5, 10, "transient"),
        Attempt("later", 1, 30, "transient"),
        Attempt("beta", 1, 23, "transient"),
        Attempt("alpha", 1, 23, "transient"),
    ]
    assert collect_due(attempts, 35, POLICY) == [
        PlannedRetry("alpha", 28),
        PlannedRetry("beta", 28),
        PlannedRetry("later", 35),
    ]


@pytest.mark.parametrize("key", [(0, "001"), (115, "商品/特价"), (115, "a:beta")])
def test_cursor_preserves_both_parts_of_published_wire_format(key):
    token = base64.urlsafe_b64encode(json.dumps(list(key), ensure_ascii=False).encode()).decode()
    assert decode_cursor(token) == key
    assert json.loads(base64.urlsafe_b64decode(encode_cursor(key)).decode()) == list(key)


@pytest.mark.parametrize("key", [(True, "a"), (7, ""), (7, None)])
def test_cursor_rejects_invalid_fields(key):
    token = base64.urlsafe_b64encode(json.dumps(list(key)).encode()).decode()
    with pytest.raises(ValueError):
        decode_cursor(token)


def test_export_resumes_after_deleted_cursor_and_breaks_timestamp_ties():
    a, b, c, d = Row("a", 100), Row("b", 100), Row("c", 100), Row("d", 101)
    initial = [d, c, b, a]
    first = export_page(iter(initial), size=2)
    assert first.rows == (a, b)
    assert first.next_cursor is not None

    current = [d, Row("b", 100, deleted=True), c, a]
    second = export_page(iter(current), size=2, after=first.next_cursor)
    assert second == Page((c, d))


def test_export_does_not_offer_empty_final_page():
    rows = [Row("dead", 91, deleted=True), Row("visible", 92), Row("tail", 93, deleted=True)]
    assert export_page(iter(rows), size=1) == Page((rows[1],))
    assert export_page(rows, size=1, after=encode_cursor((92, "visible"))) == Page(())
