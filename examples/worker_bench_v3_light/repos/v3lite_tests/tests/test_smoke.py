from store.fees import packing_fee_cents
from store.pickups import pickup_order_ids


def test_packing_fee_for_one_full_box():
    assert packing_fee_cents(4) == 250


def test_pickup_only_includes_ready_orders():
    assert pickup_order_ids([("A", False), ("B", True)]) == ["B"]
