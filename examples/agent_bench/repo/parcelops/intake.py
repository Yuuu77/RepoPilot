from parcelops.board import enqueue
from parcelops.retry_gate import can_enqueue


def receive_scan(event: dict, pending: list[dict]) -> bool:
    if event["kind"] != "scan" or not can_enqueue(event, pending):
        return False
    enqueue(pending, event)
    return True
