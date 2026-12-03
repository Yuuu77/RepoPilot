from ops_portal.registry import handler_for


def replay(operation, payload):
    """Replay a request using the same route registry as the operations console."""
    if not isinstance(payload, dict):
        raise TypeError("the replay payload must be an object")
    return handler_for(operation)(payload)
