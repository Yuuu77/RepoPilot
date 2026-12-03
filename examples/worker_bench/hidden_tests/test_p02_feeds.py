import pytest

from products.merge import merge_products
from products.normalize import Product, parse_product
from sensors.aggregate import SensorRow, summarize_sensors
from sensors.units import celsius
from subscribers.parse import Subscriber, parse_subscriber
from subscribers.reconcile import reconcile_subscribers


def test_decimal_price_retains_every_cent():
    assert parse_product({"sku": " ac ", "price": "0.29", "revision": "2"}) == Product("AC", 29, 2)
    assert parse_product({"sku": "b", "price": "12.00", "revision": "0"}).price_cents == 1200


@pytest.mark.parametrize("price", ["nan", "-1", "1.005", "inf"])
def test_product_price_validation(price):
    with pytest.raises(ValueError):
        parse_product({"sku": "a", "price": price, "revision": "1"})


def test_merge_preserves_first_version_tie_and_key_order():
    rows = [
        {"sku": sku, "price": price, "revision": revision}
        for sku, price, revision in [("Z", "2.00", "1"), ("a", "4.00", "1"), ("z", "5.00", "2"),
                                     ("Z", "7.00", "2"), ("z", "2.00", "0")]
    ]
    assert merge_products(iter(rows)) == [Product("Z", 500, 2), Product("A", 400, 1)]


@pytest.mark.parametrize("value, unit, expected", [("32", "F", 0), ("-40", " f ", -40), ("-3", " C ", -3)])
def test_temperature_scale(value, unit, expected):
    assert celsius(value, unit) == pytest.approx(expected)


@pytest.mark.parametrize("value, unit", [("nan", "c"), ("inf", "f"), ("12", "Kelvin")])
def test_invalid_temperature_rejected(value, unit):
    with pytest.raises(ValueError):
        celsius(value, unit)


def test_bad_sensor_records_do_not_affect_count_mean_or_order():
    readings = [
        {"sensor_id": "B", "temperature": "20", "unit": "c", "quality": " ok "},
        {"sensor_id": " A ", "temperature": "10", "unit": "c", "quality": "OK"},
        {"sensor_id": "A", "temperature": "-5", "unit": "c", "quality": "bad"},
        {"sensor_id": "A", "temperature": "0", "unit": "c", "quality": "ok"},
        {"quality": "discarded"},
    ]
    assert summarize_sensors(iter(readings)) == [SensorRow("A", 2, 5.0), SensorRow("B", 1, 20.0)]


def test_equal_revision_declines_consent_and_later_version_wins():
    rows = [
        {"email": address, "opt_in": consent, "revision": revision}
        for address, consent, revision in [("b@EXAMPLE.test", "yes", "2"), ("a@example.test", "no", "1"),
                                           ("b@example.test", "no", "2"), ("b@example.test", "yes", "2"),
                                           ("a@example.test", "yes", "3")]
    ]
    assert reconcile_subscribers(rows) == [
        Subscriber("b@example.test", False, 2), Subscriber("a@example.test", True, 3),
    ]


def test_local_address_case_is_preserved():
    rows = [
        {"email": "Ray@Example.test", "opt_in": "yes", "revision": "1"},
        {"email": "ray@example.test", "opt_in": "no", "revision": "2"},
    ]
    assert reconcile_subscribers(rows) == [
        Subscriber("Ray@example.test", True, 1), Subscriber("ray@example.test", False, 2),
    ]


@pytest.mark.parametrize("address, consent", [("invalid", "yes"), ("x@e..test@t", "no"), ("a@b", "maybe")])
def test_invalid_subscription_rejected(address, consent):
    with pytest.raises(ValueError):
        parse_subscriber({"email": address, "opt_in": consent, "revision": "1"})
