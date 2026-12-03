import posixpath
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit


@dataclass(frozen=True)
class Target:
    path: str
    fragment: str


def resolve_local(source: str, href: str) -> Target | None:
    """Resolve a site link from a normalized, absolute source page path."""
    parsed = urlsplit(href.strip())
    if parsed.scheme or parsed.netloc:
        return None
    path = unquote(parsed.path)
    fragment = unquote(parsed.fragment)
    if not path:
        return Target(source, fragment)
    if not path.startswith("/"):
        path = posixpath.join('/', path)
    if path.endswith("/"):
        path += "index.html"
    return Target(posixpath.normpath(path), fragment)
