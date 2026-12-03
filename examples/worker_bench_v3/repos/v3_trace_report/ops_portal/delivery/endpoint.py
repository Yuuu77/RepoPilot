from ops_portal.delivery.service import make_quote


def handle(payload):
    return make_quote(
        channel=payload.get("channel", ""),
        territory=payload.get("territory", ""),
        remote=payload.get("remote", False),
        grams=int(payload["grams"]),
        hour=int(payload["hour"]),
        expedited=payload.get("expedited", False),
    )
