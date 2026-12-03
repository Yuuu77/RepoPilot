import re
from dataclasses import dataclass


_FENCE = re.compile(r"^ {0,3}(\x60{3,}|~{3,})(.*)$")
_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*$")


@dataclass(frozen=True)
class Heading:
    level: int
    title: str


def extract_headings(markdown: str) -> list[Heading]:
    headings = []
    opened = None
    for line in markdown.splitlines():
        fence = _FENCE.match(line)
        if opened:
            if fence:
                marker, suffix = fence.groups()
                if len(marker) >= len(opened) and not suffix.strip():
                    opened = None
            continue
        if fence:
            opened = fence.group(1)
            continue
        title = _HEADING.match(line)
        if title:
            clean = re.sub(r"[ \t]+#+[ \t]*$", "", title.group(2)).strip()
            if clean:
                headings.append(Heading(len(title.group(1)), clean))
    return headings
