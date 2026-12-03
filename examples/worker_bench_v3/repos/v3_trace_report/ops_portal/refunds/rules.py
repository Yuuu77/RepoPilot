def decide_return(policy, age_days, price_cents, final_sale, opened, receipt):
    if final_sale:
        return "deny", 0, "final_sale"
    if age_days > policy["days"]:
        return "deny", 0, "outside_window"

    fee = policy["opened_fee_cents"] if opened else 0
    action = "refund" if receipt else "credit"
    return action, max(0, price_cents - fee), "eligible"
