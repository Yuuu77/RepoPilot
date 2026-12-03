from ops_portal.replenishment.service import build_recommendation


def handle(payload):
    return build_recommendation(
        cadence=payload.get("cadence", ""),
        site=payload.get("site", ""),
        on_hand=int(payload["on_hand"]),
        inbound=int(payload.get("inbound", 0)),
        reserved=int(payload.get("reserved", 0)),
    )
