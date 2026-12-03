from importlib import import_module


ROUTES = {
    "carrier.promise": ("ops_portal.delivery.endpoint", "handle"),
    "returns.preview": ("ops_portal.refunds.endpoint", "handle"),
    "supply.recommend": ("ops_portal.replenishment.endpoint", "handle"),
    "carrier.estimate": ("ops_portal.preview", "estimate_delivery"),
    "returns.estimate": ("ops_portal.preview", "estimate_refund"),
    "supply.estimate": ("ops_portal.preview", "estimate_supply"),
}


def handler_for(operation):
    module, symbol = ROUTES[operation]
    return getattr(import_module(module), symbol)
