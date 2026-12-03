from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass

from .paths import resolve_local


@dataclass(frozen=True)
class Reference:
    source: str
    href: str


@dataclass(frozen=True)
class LinkIssue:
    source: str
    href: str
    reason: str


def check_links(pages: Mapping[str, Set[str]], references: Iterable[Reference]) -> list[LinkIssue]:
    issues = []
    seen = set()
    for ref in references:
        target = resolve_local(ref.source, ref.href)
        if target is None:
            continue
        identity = ref.source, target
        if identity in seen:
            continue
        seen.add(identity)
        anchors = pages.get(target.path)
        if anchors is None:
            issues.append(LinkIssue(ref.source, ref.href, "missing-page"))
    return issues
