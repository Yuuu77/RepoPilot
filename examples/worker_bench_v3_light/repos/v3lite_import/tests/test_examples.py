from csv_import import parse_csv
from jsonl_import import parse_jsonl


def test_csv_example():
    text = 'sku,quantity\n" blue,small ",2\nblack,0\n'
    assert parse_csv(text) == [("BLUE,SMALL", 2), ("BLACK", 0)]


def test_jsonl_example():
    text = '{"sku":" blue ","quantity":2}\n\n{"sku":"black","quantity":0}\n'
    assert parse_jsonl(text) == [("BLUE", 2), ("BLACK", 0)]
