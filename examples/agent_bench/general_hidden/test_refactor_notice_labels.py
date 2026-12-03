import sys

from notices.chat import chat_payload
from notices.email import email_subject


def test_public_interfaces_preserve_results_and_order():
    labels = [" Queued ", "", "urgent", "URGENT", "queued", " A/B ", "Straße", "STRASSE"]
    before = labels.copy()
    expected = ["queued", "urgent", "a/b", "straße", "strasse"]
    assert email_subject(order_id="O-23", labels=labels) == "[O-23] " + ", ".join(expected)
    assert chat_payload(order_id="O-23", labels=labels) == {
        "order_id": "O-23", "labels": expected, "notify": True,
    }
    assert labels == before
    assert email_subject("O-23", [" ", "\t"]) == "[O-23]"
    assert chat_payload("O-23", []) == {"order_id": "O-23", "labels": [], "notify": False}


def test_both_entry_points_call_shared_helper():
    from notices.labels import normalize_labels

    labels = [" Queue ", "queue", "\t", "Pending"]
    assert normalize_labels(labels) == ["queue", "pending"]
    for formatter in (email_subject, chat_payload):
        called = []
        previous = sys.getprofile()

        def profile(frame, event, _arg):
            if event == "call" and frame.f_code is normalize_labels.__code__:
                called.append(True)

        try:
            sys.setprofile(profile)
            formatter("O-39", labels)
        finally:
            sys.setprofile(previous)
        assert called, f"{formatter.__name__} must use the shared label normalizer"
