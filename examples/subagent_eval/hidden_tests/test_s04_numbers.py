import pytest
from parse_numbers import parse_numbers

def test_whitespace():
    assert parse_numbers(" 1, 2 , -3 ") == [1, 2, -3]

def test_blank_elements():
    assert parse_numbers("1,, , 2,") == [1, 2]

def test_empty_string():
    assert parse_numbers("") == []

def test_trailing_separator():
    assert parse_numbers("3,") == [3]

def test_invalid_number():
    with pytest.raises(ValueError):
        parse_numbers("1,not-a-number")
