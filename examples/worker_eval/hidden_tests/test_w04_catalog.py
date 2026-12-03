import pytest

from catalog.paging import Page, paginate
from catalog.ranking import ItemStats, rank
from catalog.search import Product, search


def test_search_requires_all_query_terms_across_both_fields():
    a = Product("A", "Field table", "Red oak finish", ("home",))
    b = Product("B", "Field chair", "Maple finish", ("home",))
    c = Product("C", "Red chair", "Plain seat", ("home",))
    d = Product("D", "Red field table", "", ("home",), active=False)
    assert search([b, a, c, d], "  RED   field  ") == [a]


def test_search_requires_all_tags_ignoring_case_and_keeps_input_order():
    a = Product("A", "Mat", "", ("Home", "Sale"))
    b = Product("B", "Mat", "", ("HOME",))
    c = Product("C", "Mat", "", ("Sale", "Home", "Outlet"))
    d = Product("D", "Mat", "", ("Home", "Sale"), active=False)
    assert search(iter([c, b, d, a]), "", iter(["home", "SALE"])) == [c, a]


def test_search_unicode_casefold_and_empty_result():
    a = Product("A", "Straße", "Book", ())
    assert search([a], "STRASSE") == [a]
    assert search([a], "unknown") == []


def test_rank_compares_rates_not_order_counts():
    a = ItemStats("A", 90, 50)
    b = ItemStats("B", 100, 51)
    c = ItemStats("C", 0, 0)
    assert rank(iter([b, c, a])) == [a, b, c]


def test_rank_breaks_rate_ties_by_views_then_sku():
    a = ItemStats("A", 200, 20)
    b = ItemStats("B", 200, 20)
    c = ItemStats("C", 100, 10)
    d = ItemStats("D", 0, 0)
    assert rank([c, b, d, a]) == [a, b, c, d]


def test_rank_handles_ratios_closer_than_float_precision():
    large = 2**58
    lower = ItemStats("A", 4 * large, large)
    higher = ItemStats("B", 2 * large, large // 2 + 1)
    assert rank([lower, higher]) == [higher, lower]


@pytest.mark.parametrize("item", [ItemStats("A", -1, 0), ItemStats("A", 2, -1), ItemStats("A", 2, 3)])
def test_invalid_counts_are_rejected(item):
    with pytest.raises(ValueError):
        rank([item])


def test_pagination_round_trip_with_exclusive_cursor():
    items = ("D", "A", "G", "B", "U")
    first = paginate(items, None, 2)
    second = paginate(items, first.next_cursor, 2)
    third = paginate(items, second.next_cursor, 2)
    assert first == Page(("D", "A"), "A")
    assert second == Page(("G", "B"), "B")
    assert third == Page(("U",), None)
    assert first.items + second.items + third.items == items


def test_pagination_has_no_cursor_at_exact_boundary_or_end():
    assert paginate(["X", "Y"], None, 2) == Page(("X", "Y"), None)
    assert paginate(["X", "Y"], "Y", 2) == Page((), None)
    assert paginate([], None, 5) == Page((), None)


@pytest.mark.parametrize("cursor, limit", [("missing", 2), (None, 0), (None, 51)])
def test_pagination_rejects_invalid_input(cursor, limit):
    with pytest.raises(ValueError):
        paginate(["A"], cursor, limit)
