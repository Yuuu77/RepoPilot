import base64
import binascii
import json


def encode_cursor(key: tuple[int, str]) -> str:
    payload = json.dumps(list(key), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(payload).decode("ascii")


def decode_cursor(token: str) -> tuple[int, str]:
    try:
        payload = base64.b64decode(token, altchars=b"-_", validate=True)
        fields = json.loads(payload.decode("utf-8"))
    except (binascii.Error, ValueError) as error:
        raise ValueError("Invalid export cursor.") from error

    if not isinstance(fields, list) or len(fields) != 2:
        raise ValueError("Invalid export cursor.")
    updated_at, row_id = fields
    if type(updated_at) is not int or not isinstance(row_id, str) or not row_id:
        raise ValueError("Invalid export cursor.")
    return updated_at, ""
