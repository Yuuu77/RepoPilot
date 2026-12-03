from ..contracts import Movement
from .normalize import namespace_tag, normalize_record

SOURCE = "carriers"


def read_batch(payload: str) -> tuple[Movement, ...]:
    """Read a carrier's namespaced XML transfer batch."""
    raise NotImplementedError("Import carrier movements into inventory movement records")
