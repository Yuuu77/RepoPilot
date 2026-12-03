from products.merge import merge_products
from products.normalize import Product
from sensors.aggregate import SensorRow, summarize_sensors
from subscribers.parse import Subscriber
from subscribers.reconcile import reconcile_subscribers


def test_manifest_import():
    rows = [{"sku": " a-1 ", "price": "0.29", "revision": "1"}]
    assert merge_products(rows) == [Product("A-1", 29, 1)]


def test_sensor_values_share_units():
    rows = [{"sensor_id": "A", "temperature": "50", "unit": "F", "quality": "OK"}]
    assert summarize_sensors(rows) == [SensorRow("A", 1, 10.0)]


def test_subscriber_import_preserves_local_case():
    rows = [{"email": "Ray@EXAMPLE.test", "opt_in": "yes", "revision": "1"}]
    assert reconcile_subscribers(rows) == [Subscriber("Ray@example.test", True, 1)]
