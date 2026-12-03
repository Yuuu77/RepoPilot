from accounts.normalize import normalize_email
from accounts.users import same_user

def test_trim_whitespace():
    assert normalize_email("  A@EXAMPLE.COM  ") == "a@example.com"

def test_case_insensitive():
    assert same_user("A@example.com", "a@EXAMPLE.COM") is True

def test_trimmed_comparison():
    assert same_user("  A@example.com", "a@example.com  ") is True

def test_different_users():
    assert same_user("a@example.com", "b@example.com") is False
