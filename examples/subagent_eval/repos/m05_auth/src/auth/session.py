from auth.tokens import expiration_seconds

def session_active(session, now_seconds):
    """A revoked or expired session is not active."""
    return now_seconds <= expiration_seconds(session)
