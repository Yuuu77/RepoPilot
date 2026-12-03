def choose_service(subtotal_cents: int, express: bool) -> str:
    if express:
        return "express"
    if subtotal_cents >= 5000:
        return "standard_free"
    return "standard"


def service_fee(service: str) -> int:
    return {"express": 1295, "standard_free": 0, "standard": 595}[service]


def quote_shipping(subtotal_cents: int, express: bool) -> dict:
    service = choose_service(subtotal_cents, express)
    return {"service": service, "fee_cents": service_fee(service)}
