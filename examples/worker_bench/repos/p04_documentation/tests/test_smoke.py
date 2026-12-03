from headings.toc import build_toc
from links.check import LinkIssue, Reference, check_links


def test_toc_suffixes_stay_unique():
    assert [entry.slug for entry in build_toc("# Intro\n# Intro\n## Intro")] == [
        "intro", "intro-2", "intro-3",
    ]


def test_relative_targets_use_the_source_folder():
    pages = {"/guide/home.html": set(), "/guide/start.html": {"top"}}
    refs = [Reference("/guide/home.html", "start.html#top"),
            Reference("/guide/home.html", "#missing")]
    assert check_links(pages, refs) == [LinkIssue("/guide/home.html", "#missing", "missing-anchor")]
