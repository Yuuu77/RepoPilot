import pytest
from calculator import divide


def test_positive_division():
    assert divide(8, 2) == 4


def test_negative_numerator():
    assert divide(-8, 2) == -4


def test_negative_denominator():
    assert divide(8, -2) == -4


def test_two_negatives():
    assert divide(-8, -2) == 4


def test_zero_denominator():
    with pytest.raises(ValueError):
        divide(8, 0)
