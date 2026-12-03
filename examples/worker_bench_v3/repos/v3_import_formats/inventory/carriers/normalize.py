from xml.etree.ElementTree import Element

from ..contracts import Movement

NAMESPACE = "urn:stock:transfers:v1"
DIRECTIONS = {"inbound": 1, "outbound": -1}
TIMESTAMP_FORMAT = "%Y%m%dT%H%M%SZ"


def namespace_tag(name: str) -> str:
    return f"{{{NAMESPACE}}}{name}"


def normalize_record(node: Element) -> Movement:
    """Translate a carrier movement element into an inventory record."""
    raise NotImplementedError("Normalize carrier fields")
