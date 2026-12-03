FREE_SHIPPING_MINIMUM = 100


def remaining_until_free_shipping(subtotal: int) -> int:
    return max(0, FREE_SHIPPING_MINIMUM - subtotal)


def shipping_fee(subtotal: int) -> int:
    return 10 if remaining_until_free_shipping(subtotal) else 0
