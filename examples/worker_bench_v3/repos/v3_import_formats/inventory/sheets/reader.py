from ..contracts import Movement
from .normalize import normalize_record

SOURCE = "sheets"
REQUIRED_HEADERS = {"event_id", "sku", "warehouse", "operation", "units", "occurred_utc"}


def read_batch(payload: str) -> tuple[Movement, ...]:
    """Read the spreadsheet vendor's CSV export."""
    raise NotImplementedError("Import spreadsheet rows into inventory movement records")
