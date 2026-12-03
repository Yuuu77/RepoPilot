from dispatch.limits import Limits
from dispatch.plans import Parcel, Shipment, plan_shipments
from refunds.ledger import Purchase, Refund, ReturnRequest, approve_returns


def test_dispatch_accepts_exact_weight_limit():
    parcels = [Parcel("A", "local", 3), Parcel("B", "local", 2)]
    assert plan_shipments(parcels, Limits(2, 5)) == [Shipment("local", ("A", "B"), 5)]


def test_refunds_allocate_rounding_once():
    purchases = {"A": Purchase(100, 3)}
    assert approve_returns(purchases, [ReturnRequest("A", 1), ReturnRequest("A", 2)]) == [
        Refund("A", 1, 34), Refund("A", 2, 66),
    ]
