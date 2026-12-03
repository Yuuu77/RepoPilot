from collections.abc import Mapping

from ..contracts import Movement

CHANGE_KINDS = {"put": 1, "pick": -1}


def normalize_record(fields: Mapping[str, object]) -> Movement:
    """Translate one scanner object, including its nested fields."""
    raise NotImplementedError("Normalize scanner fields")
