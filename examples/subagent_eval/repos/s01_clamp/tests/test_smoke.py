from bounds import clamp

def test_api_present():
    assert callable(clamp)
