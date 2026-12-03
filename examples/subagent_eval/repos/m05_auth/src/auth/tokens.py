def expiration_seconds(session):
    """Session issued_at is seconds; ttl_minutes is minutes."""
    return session["issued_at"] + session["ttl_minutes"]
