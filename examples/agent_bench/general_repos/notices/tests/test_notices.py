from notices.chat import chat_payload
from notices.email import email_subject


def test_subject_labels_keep_input_order():
    assert email_subject("O-08", [" New ", "urgent", "new"]) == "[O-08] new, urgent"


def test_chat_marks_urgent_orders():
    assert chat_payload("O-08", ["Urgent", "", "urgent"]) == {
        "order_id": "O-08", "labels": ["urgent"], "notify": True,
    }


def test_empty_labels_preserve_plain_subject():
    assert email_subject("O-08", ["\t"]) == "[O-08]"
