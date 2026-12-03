from ..contracts import Movement
from .normalize import normalize_record

SOURCE = "scanners"


def read_batch(payload: str) -> tuple[Movement, ...]:
    """Read one JSON document per scanner event line."""
    raise NotImplementedError("Import scanner events into inventory movement records")
