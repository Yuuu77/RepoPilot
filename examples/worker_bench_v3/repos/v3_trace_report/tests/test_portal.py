from ops_portal.gateway import replay


def test_registered_workflows_return_objects():
    assert isinstance(replay("carrier.promise", {"grams": 650, "hour": 10}), dict)
    assert isinstance(replay("returns.preview", {"age_days": 2, "price_cents": 1700}), dict)
    assert isinstance(replay("supply.recommend", {"on_hand": 20}), dict)
