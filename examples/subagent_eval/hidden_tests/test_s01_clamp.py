import pytest
from bounds import clamp

def test_below():
    assert clamp(-9, 1, 10) == 1

def test_inside():
    assert clamp(5, 1, 10) == 5

def test_above():
    assert clamp(20, 1, 10) == 10

def test_exact_boundaries():
    assert clamp(1, 1, 10) == 1
    assert clamp(10, 1, 10) == 10

def test_reversed_bounds():
    with pytest.raises(ValueError):
        clamp(5, 10, 1)
