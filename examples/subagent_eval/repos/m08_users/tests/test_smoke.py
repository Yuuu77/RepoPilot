from accounts.users import same_user

def test_api_present():
    assert callable(same_user)
