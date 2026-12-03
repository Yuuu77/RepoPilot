from catalog.paging import Page, paginate
from catalog.ranking import ItemStats, rank
from catalog.search import Product, search


def test_search_uses_description():
    product = Product("table", "Table", "Foldable walnut table", ("home",))
    assert search([product], "FOLDABLE") == [product]


def test_rank_is_by_conversion_rate():
    starter = ItemStats("starter", 12, 6)
    popular = ItemStats("popular", 100, 20)
    assert rank([popular, starter]) == [starter, popular]


def test_pagination_starts_after_cursor():
    assert paginate(["A", "B", "C"], "A", 2) == Page(("B", "C"), None)
