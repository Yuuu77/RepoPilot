from dataclasses import dataclass

from .parser import extract_headings


@dataclass(frozen=True)
class TocEntry:
    level: int
    title: str
    slug: str


def _slug(title: str) -> str:
    chars = (ch if ch.isalnum() else "-" for ch in title.casefold())
    return "-".join(part for part in "".join(chars).split("-") if part) or "section"


def build_toc(markdown: str, max_level: int = 3) -> list[TocEntry]:
    if not 1 <= max_level <= 6:
        raise ValueError("max_level must be between 1 and 6")
    used: set[str] = set()
    entries = []
    for heading in extract_headings(markdown):
        if heading.level > max_level:
            continue
        base = _slug(heading.title)
        slug = base
        suffix = 2
        if slug in used:
            slug = f"{base}-{suffix}"
            suffix += 1
        used.add(slug)
        entries.append(TocEntry(heading.level, heading.title, slug))
    return entries
