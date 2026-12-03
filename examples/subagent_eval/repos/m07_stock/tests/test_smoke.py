from stock.orders import reserve

def test_api_present():
    assert callable(reserve)
