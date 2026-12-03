from auth.session import session_active
from auth.tokens import expiration_seconds

def test_minutes_conversion():
    item = {"issued_at": 100, "ttl_minutes": 2, "revoked": False}
    assert expiration_seconds(item) == 220

def test_active_before_expiration():
    item = {"issued_at": 100, "ttl_minutes": 2, "revoked": False}
    assert session_active(item, 219) is True

def test_expiration_exclusive():
    item = {"issued_at": 100, "ttl_minutes": 2, "revoked": False}
    assert session_active(item, 220) is False

def test_revoked_even_when_not_expired():
    item = {"issued_at": 100, "ttl_minutes": 2, "revoked": True}
    assert session_active(item, 101) is False
