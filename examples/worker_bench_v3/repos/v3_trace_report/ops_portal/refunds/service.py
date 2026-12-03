from ops_portal.refunds.policy import get_policy
from ops_portal.refunds.rules import decide_return


def preview_return(sale_kind, segment, age_days, price_cents, final_sale, opened, receipt):
    if age_days < 0 or price_cents < 0:
        raise ValueError("invalid purchase age or price")

    profile, policy = get_policy(sale_kind, segment)
    action, cents, reason = decide_return(policy, age_days, price_cents, final_sale, opened, receipt)
    return {"profile": profile, "action": action, "cents": cents, "reason": reason}
