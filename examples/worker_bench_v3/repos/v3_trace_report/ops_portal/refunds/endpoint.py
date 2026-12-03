from ops_portal.refunds.service import preview_return


def handle(payload):
    return preview_return(
        sale_kind=payload.get("sale_kind", ""),
        segment=payload.get("segment", ""),
        age_days=int(payload["age_days"]),
        price_cents=int(payload["price_cents"]),
        final_sale=payload.get("final_sale", False),
        opened=payload.get("opened", False),
        receipt=payload.get("receipt", False),
    )
