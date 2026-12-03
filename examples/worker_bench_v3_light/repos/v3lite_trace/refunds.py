def refund_percent(days_since_purchase: int) -> int:
    if days_since_purchase <= 14:
        return 90
    return 0


def quote_refund(price_cents: int, days_since_purchase: int) -> dict:
    percent = refund_percent(days_since_purchase)
    return {"percent": percent, "refund_cents": price_cents * percent // 100}
