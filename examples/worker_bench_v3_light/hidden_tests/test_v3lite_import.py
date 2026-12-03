import pytest

from csv_import import parse_csv
from jsonl_import import parse_jsonl


def test_csv_preserves_quoted_fields_and_order():
    text = '\nsku,quantity\n" small,blue ",0\n\nsmall,3\nsmall,1\n'
    assert parse_csv(text) == [("SMALL,BLUE", 0), ("SMALL", 3), ("SMALL", 1)]


def test_csv_empty_input():
    assert parse_csv("  \n") == []
    assert parse_csv("sku,quantity\n") == []


def test_csv_invalid_rows():
    for text in (
        "quantity,sku\n3,x\n",
        "sku,quantity\nx,-1\n",
        "sku,quantity\nx,2.5\n",
        "sku,quantity\n ,3\n",
        "sku,quantity\nx,3,extra\n",
    ):
        with pytest.raises(ValueError):
            parse_csv(text)


def test_jsonl_preserves_order_and_ignores_extra_fields():
    text = '{"sku":" x ","quantity":0,"warehouse":"west"}\n \n{"quantity":2,"sku":"x"}'
    assert parse_jsonl(text) == [("X", 0), ("X", 2)]


def test_jsonl_empty_input():
    assert parse_jsonl("\n  \n") == []


def test_jsonl_invalid_rows():
    for text in (
        '{"sku":"x","quantity":true}',
        '{"sku":"x","quantity":"3"}',
        '{"sku":"x","quantity":-1}',
        '{"sku":" " , "quantity":1}',
        '{"sku": 2, "quantity":1}',
        '{"sku":"x"}',
        "[]",
        "{oops}",
    ):
        with pytest.raises(ValueError):
            parse_jsonl(text)
