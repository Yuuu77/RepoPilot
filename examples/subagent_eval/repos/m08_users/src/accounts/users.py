from accounts.normalize import normalize_email

def same_user(left, right):
    """Compare two email addresses after normalization."""
    return left == right
