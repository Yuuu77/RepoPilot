from billing.invoice import invoice_total

def test_api_present():
    assert callable(invoice_total)
