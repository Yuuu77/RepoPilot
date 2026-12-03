from shipping.cutoff import qualifies_for_same_day
from stock.alerts import reorder_alerts


def test_stock_at_threshold_triggers_reorder_alert():
    assert reorder_alerts({"A": 3, "B": 4, "C": 2}, 3) == ["A", "C"]


def test_order_at_cutoff_is_sent_on_next_day():
    assert not qualifies_for_same_day(960, 960)
