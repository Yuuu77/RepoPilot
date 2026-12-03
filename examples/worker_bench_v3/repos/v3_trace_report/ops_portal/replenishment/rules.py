def plan_order(limits, effective):
    if not limits["enabled"]:
        return "hold", 0
    if effective > limits["safety"]:
        return "skip", 0

    pack = limits["pack"]
    missing = max(limits["target"] - effective, 0)
    quantity = (missing + pack - 1) // pack * pack
    cap = limits["max_order"] // pack * pack
    units = min(quantity, cap)
    return ("order", units) if units else ("hold", 0)
