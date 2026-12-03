import pytest

from dispatch.limits import Limits, can_add
from dispatch.plans import Parcel, Shipment, plan_shipments
from refunds.amounts import refund_amount
from refunds.ledger import Purchase, Refund, ReturnRequest, approve_returns


def test_limits_count_and_weight_inclusive():
    assert can_add(1, 9, 1, Limits(2, 10))
    assert not can_add(2, 8, 1, Limits(2, 10))
    assert not can_add(1, 9, 2, Limits(2, 10))


def test_destination_order_next_fit_and_no_mixing():
    parcels = [Parcel("1", " Z ", 7), Parcel("2", "A", 10), Parcel("3", "Z", 6),
               Parcel("4", "Z", 2), Parcel("5", "Z", 2), Parcel("6", "A", 1)]
    assert plan_shipments(iter(parcels), Limits(2, 10)) == [
        Shipment("Z", ("1",), 7), Shipment("Z", ("3", "4"), 8), Shipment("Z", ("5",), 2),
        Shipment("A", ("2",), 10), Shipment("A", ("6",), 1),
    ]


@pytest.mark.parametrize("weight", [0, -1, 11])
def test_oversized_and_invalid_parcels_rejected(weight):
    with pytest.raises(ValueError):
        plan_shipments([Parcel("A", "A", weight)], Limits(2, 10))


@pytest.mark.parametrize("offset, quantity, expected", [(0, 2, 52), (1, 2, 51), (2, 2, 50)])
def test_purchase_rounding_uses_offset(offset, quantity, expected):
    assert refund_amount(102, 4, offset, quantity) == expected


def test_interleaved_returns_accumulate_per_sku():
    purchases = {"A": Purchase(18, 4, 1), "B": Purchase(5, 1)}
    requests = [ReturnRequest("A", 1), ReturnRequest("B", 1), ReturnRequest("A", 2)]
    assert approve_returns(purchases, iter(requests)) == [Refund("A", 1, 5),
                                                         Refund("B", 1, 5), Refund("A", 2, 8)]
    assert purchases["A"].returned == 1


@pytest.mark.parametrize("requests", [
    [ReturnRequest("A", 2), ReturnRequest("A", 2)],
    [ReturnRequest("A", 1), ReturnRequest("unbought", 1)],
    [ReturnRequest("A", 0)],
])
def test_invalid_return_batch_rejected(requests):
    purchase = Purchase(35, 4, 1)
    purchases = {"A": purchase}
    with pytest.raises(ValueError):
        approve_returns(purchases, requests)
    assert purchases == {"A": purchase}
