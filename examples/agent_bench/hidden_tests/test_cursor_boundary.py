import pytest

from parcelops.picklist import list_page


def test_cursor_advances_exclusively_even_when_zero():
    ready = [{"seq": 8, "id": "C"}, {"seq": -2, "id": "A"}, {"seq": 0, "id": "B"}]
    assert list_page(ready, limit=2) == ([ready[1], ready[2]], 0)
    assert list_page(ready, after=0, limit=2) == ([ready[0]], None)
    assert [row["seq"] for row in ready] == [8, -2, 0]


def test_full_final_page_has_no_follow_on():
    ready = [{"seq": 18}, {"seq": 12}, {"seq": 16}]
    assert list_page(ready, after=13, limit=2) == ([{"seq": 16}, {"seq": 18}], None)
    assert list_page(ready, limit=3)[1] is None


def test_sparse_and_out_of_range_cursors():
    ready = [{"seq": 20}, {"seq": 10}, {"seq": 15}]
    assert list_page(ready, after=12, limit=1) == ([{"seq": 15}], 15)
    assert list_page(ready, after=20, limit=1) == ([], None)
    assert list_page([], limit=1) == ([], None)


def test_invalid_limit_remains_rejected():
    with pytest.raises(ValueError):
        list_page([], limit=0)
