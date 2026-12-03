"""Simplified estimates for the order-entry preview screen."""


def estimate_delivery(payload):
    return {"estimated_days": 3 if payload.get("expedited") else 5}


def estimate_refund(payload):
    return {"estimated_cents": max(0, payload["price_cents"] - 150)}


def estimate_supply(payload):
    return {"suggested_units": max(0, 24 - payload["on_hand"])}
