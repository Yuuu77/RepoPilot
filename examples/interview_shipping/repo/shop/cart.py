from .shipping import shipping_fee


def shipping_message(subtotal: int) -> str:
    remaining = max(0, 100 - subtotal)
    return f"再买{remaining}元包邮" if remaining else "已包邮"


def checkout_total(subtotal: int) -> int:
    return subtotal + shipping_fee(subtotal)
