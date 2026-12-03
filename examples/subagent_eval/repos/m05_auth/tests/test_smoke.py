from auth.session import session_active

def test_api_present():
    assert callable(session_active)
