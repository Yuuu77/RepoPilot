from ops_portal.delivery.policy import read_schedule
from ops_portal.delivery.rules import choose_service


def make_quote(channel, territory, remote, grams, hour, expedited):
    if grams <= 0 or not 0 <= hour <= 23:
        raise ValueError("invalid parcel weight or quote hour")

    profile, schedule = read_schedule(channel, territory)
    service, days, rolled = choose_service(schedule, remote, grams, hour, expedited)
    return {"profile": profile, "service": service, "days": days, "rolled": rolled}
