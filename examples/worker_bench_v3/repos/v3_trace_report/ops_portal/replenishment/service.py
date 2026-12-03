from ops_portal.replenishment.policy import load_limits
from ops_portal.replenishment.rules import plan_order


def build_recommendation(cadence, site, on_hand, inbound, reserved):
    if min(on_hand, inbound, reserved) < 0:
        raise ValueError("inventory counts must be nonnegative")

    profile, limits = load_limits(cadence, site)
    effective = on_hand + inbound - reserved
    action, units = plan_order(limits, effective)
    return {"profile": profile, "action": action, "units": units, "effective": effective}
