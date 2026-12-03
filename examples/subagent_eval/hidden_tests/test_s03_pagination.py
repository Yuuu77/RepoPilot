import pytest
from paging import paginate

def test_first_page():
    assert paginate(list(range(10)), 1, 3) == [0, 1, 2]

def test_middle_page():
    assert paginate(list(range(10)), 2, 3) == [3, 4, 5]

def test_last_partial():
    assert paginate(list(range(10)), 4, 3) == [9]

def test_beyond_end():
    assert paginate(list(range(3)), 4, 2) == []

def test_bad_input():
    with pytest.raises(ValueError): paginate([1], 0, 2)
    with pytest.raises(ValueError): paginate([1], 1, 0)
