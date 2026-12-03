from collections_ext import unique_in_order

def test_numbers_order():
    assert unique_in_order([3, 1, 3, 2, 1]) == [3, 1, 2]

def test_strings():
    assert unique_in_order(["z", "a", "z", "b"]) == ["z", "a", "b"]

def test_empty():
    assert unique_in_order([]) == []

def test_case_sensitive():
    assert unique_in_order(["a", "A", "a"]) == ["a", "A"]
