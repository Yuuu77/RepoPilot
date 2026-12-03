from collections.abc import Mapping

from ..contracts import Movement

OPERATIONS = {"received": 1, "shipped": -1}
TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"


def normalize_record(fields: Mapping[str, str]) -> Movement:
    """Translate one structurally parsed spreadsheet record."""
    raise NotImplementedError("Normalize spreadsheet fields")
