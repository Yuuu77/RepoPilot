import pytest

from headings.parser import Heading, extract_headings
from headings.toc import TocEntry, build_toc
from links.check import LinkIssue, Reference, check_links
from links.paths import Target, resolve_local


def test_fence_closing_must_match_type_length_and_empty_suffix():
    fence = chr(96) * 4
    lines = ["# Visible", fence + "python", "~~~~", "## Hidden after wrong fence",
             fence[:-1], "# Hidden after short fence", fence + " still code",
             "## Hidden after suffix", fence, "  ## Shown ##"]
    assert extract_headings("\n".join(lines)) == [Heading(1, "Visible"), Heading(2, "Shown")]


def test_level_filter_precedes_slug_assignment_and_collisions_are_global():
    text = "#### Intro\n# Intro-2\n## Intro\n## Intro\n## Über Café\n### Intro"
    assert build_toc(text, 3) == [
        TocEntry(1, "Intro-2", "intro-2"), TocEntry(2, "Intro", "intro"),
        TocEntry(2, "Intro", "intro-3"), TocEntry(2, "Über Café", "über-café"),
        TocEntry(3, "Intro", "intro-4"),
    ]


@pytest.mark.parametrize("level", [0, 7])
def test_toc_level_rejected(level):
    with pytest.raises(ValueError):
        build_toc("# Intro", level)


@pytest.mark.parametrize("href, expected", [
    ("tips/?track=1#start", Target("/guides/tips/index.html", "start")),
    ("../topics/a%20b.html#two%20words", Target("/topics/a b.html", "two words")),
    ("#anchor", Target("/guides/main.html", "anchor")),
    ("/", Target("/index.html", "")),
    ("//example.test/guides", None),
    ("https://example.test/other", None),
])
def test_site_targets_are_resolved_and_decoded(href, expected):
    assert resolve_local("/guides/main.html", href) == expected


def test_link_issues_are_typed_deduplicated_and_stable():
    pages = {"/guide/main.html": {"top"}, "/guide/next.html": {"yes"}, "/guide/toc.html": set()}
    refs = [
        Reference("/guide/main.html", "next.html?src=1#yes"),
        Reference("/guide/main.html", "./next.html?src=2#no"),
        Reference("/guide/main.html", "/guide/next.html#no"),
        Reference("/guide/main.html", "toc.html"),
        Reference("/guide/main.html", "#lost"),
        Reference("/guide/main.html", "../missing/"),
        Reference("/guide/main.html", "https://example.test/missing"),
    ]
    assert check_links(pages, iter(refs)) == [
        LinkIssue("/guide/main.html", "./next.html?src=2#no", "missing-anchor"),
        LinkIssue("/guide/main.html", "#lost", "missing-anchor"),
        LinkIssue("/guide/main.html", "../missing/", "missing-page"),
    ]
