from datetime import datetime, timezone
import json

import pytest

from inventory.contracts import ImportIssue, Movement
from inventory.importer import load_movements


def at(hour, minute=0):
    return datetime(2026, 6, 12, hour, minute, tzinfo=timezone.utc)


def assert_issue(source, payload, record):
    with pytest.raises(ImportIssue) as result:
        load_movements(source, payload)
    assert (result.value.source, result.value.record) == (source, record)


CSV_HEADER = "event_id,sku,warehouse,operation,units,occurred_utc\n"
CSV_ROW = "x1,L-8,B-1,received,3,2026-06-12 01:00:00\n"


def test_csv_reordered_columns_bom_quotes_and_blank_records():
    payload = (
        "\ufeffwarehouse,units,sku,event_id,source,occurred_utc,operation\r\n"
        ' xy-2 ,2, bx-3 ,"ref,1",spreadsheet,2026-06-12 07:00:00,shipped\r\n'
        "\r\n"
        "xy-4,5,x-8,ref2,spreadsheet,2026-06-12 07:11:00,received\r\n"
    )
    assert load_movements("sheets", payload) == (
        Movement("ref,1", "BX-3", "XY-2", -2, at(7)),
        Movement("ref2", "X-8", "XY-4", 5, at(7, 11)),
    )


def test_csv_header_only():
    assert load_movements("sheets", CSV_HEADER) == ()


@pytest.mark.parametrize(
    "payload, record",
    [
        ("sku,event_id\n", 0),
        (CSV_HEADER.rstrip("\n") + ",sku\n", 0),
        (CSV_HEADER + '"unterminated', 0),
        (CSV_HEADER + CSV_ROW + "too,few\n", 2),
        (CSV_HEADER + CSV_ROW + "\n x1 ,B-2,W-1,received,4,2026-06-12 01:00:00\n", 2),
        (CSV_HEADER + CSV_ROW.replace(",3,", ",2.5,"), 1),
        (CSV_HEADER + CSV_ROW.replace("received", "removed"), 1),
        (CSV_HEADER + CSV_ROW.replace("2026-06-12", "2026-06-31"), 1),
        (CSV_HEADER + CSV_ROW.replace("L-8", "L 8"), 1),
    ],
)
def test_csv_errors_include_record_position(payload, record):
    assert_issue("sheets", payload, record)


def scan(reference="scan-1", change=None, **fields):
    return json.dumps({
        "id": reference,
        "item": {"sku": " SKU-1 "},
        "site": {"code": "west-1"},
        "change": {"kind": "pick", "count": 4} if change is None else change,
        "at": "2026-06-12T10:15:00+02:30",
        **fields,
    })


def test_ndjson_order_nested_values_blank_lines_and_utc():
    payload = "\n" + scan() + "\n  \n" + scan(
        "scan-2", change={"kind": "put", "count": 9},
        site={"code": "WEST-5", "label": "Dock"}, at="2026-06-12T09:00:00Z",
    )
    assert load_movements("scanners", payload) == (
        Movement("scan-1", "SKU-1", "WEST-1", -4, at(7, 45)),
        Movement("scan-2", "SKU-1", "WEST-5", 9, at(9)),
    )


@pytest.mark.parametrize(
    "payload, record",
    [
        (scan() + "\n\n" + "{broken json", 3),
        (scan() + "\n" + '["not", "an", "object"]', 2),
        (scan() + "\n" + scan(" scan-1 "), 2),
        (scan(item=["invalid"]), 1),
        (scan(change={"kind": "put", "count": True}), 1),
        (scan(change={"kind": "put", "count": "3"}), 1),
        (scan(change={"kind": "put", "count": 3.0}), 1),
        (scan(change={"kind": "pick", "count": 0}), 1),
        (scan(at="2026-06-12T10:15:00"), 1),
    ],
)
def test_ndjson_errors_include_physical_line(payload, record):
    assert_issue("scanners", payload, record)


XML_ROW = (
    '<c:movement id="out-1" direction="outbound">'
    "<c:sku> s-18 </c:sku><c:warehouse> w-3 </c:warehouse>"
    "<c:units>09</c:units><c:at>20260612T091500Z</c:at>"
    "</c:movement>"
)


def carrier(*rows):
    return '<c:transfers xmlns:c="urn:stock:transfers:v1">' + "".join(rows) + "</c:transfers>"


def test_xml_prefix_order_extras_and_signed_units():
    second = XML_ROW.replace("out-1", "in-2").replace("outbound", "inbound")
    second = second.replace("</c:movement>", "<c:note>Fragile</c:note></c:movement>")
    assert load_movements("carriers", carrier(XML_ROW, second)) == (
        Movement("out-1", "S-18", "W-3", -9, at(9, 15)),
        Movement("in-2", "S-18", "W-3", 9, at(9, 15)),
    )


def test_xml_well_formed_empty_batch():
    assert load_movements("carriers", carrier()) == ()


@pytest.mark.parametrize(
    "payload, record",
    [
        ("<transfers/>", 0),
        ("<transfers", 0),
        (carrier(XML_ROW, "<c:entry/>"), 2),
        (carrier(XML_ROW, XML_ROW.replace('id="out-1"', 'id=" out-1 "')), 2),
        (carrier(XML_ROW.replace("<c:units>09</c:units>", "<c:units>-3</c:units>")), 1),
        (carrier(XML_ROW.replace("</c:movement>", "<c:sku>extra</c:sku></c:movement>")), 1),
        (carrier(XML_ROW.replace("<c:at>20260612T091500Z</c:at>", "")), 1),
        (carrier(XML_ROW.replace("outbound", "unknown")), 1),
        (carrier(XML_ROW.replace("T091500Z", "T321500Z")), 1),
    ],
)
def test_xml_errors_include_movement_index(payload, record):
    assert_issue("carriers", payload, record)
