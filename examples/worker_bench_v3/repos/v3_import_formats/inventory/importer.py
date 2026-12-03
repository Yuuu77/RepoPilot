from .carriers.reader import read_batch as read_carriers
from .contracts import ImportIssue, Movement
from .scanners.reader import read_batch as read_scanners
from .sheets.reader import read_batch as read_sheets

_READERS = {
    "sheets": read_sheets,
    "scanners": read_scanners,
    "carriers": read_carriers,
}


def load_movements(source: str, payload: str) -> tuple[Movement, ...]:
    """Read a vendor batch into importable inventory movements."""
    if source not in _READERS:
        raise ImportIssue(source, 0, "unknown data source")
    if not payload.strip():
        return ()
    return _READERS[source](payload)
