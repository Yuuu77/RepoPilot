"""S03-inspired permissions: fast read-only path, explicit ask, hard deny."""
from __future__ import annotations

import os
import shlex

import pytest

from repopilot.core.shell_policy import (
    POLICY_VERSION,
    read_only_find,
    read_only_grep,
    read_only_rg,
    review_shell,
    safe_discard_redirect,
)


@pytest.mark.parametrize("redirect", ["2>/dev/null", ">/dev/null", "1>/dev/null"])
def test_literal_discard_redirect_is_recognized(redirect):
    assert safe_discard_redirect(redirect)


@pytest.mark.parametrize("redirect", [
    "2>errors.log", "2>../outside.txt", "2>$LOG", "2>$(echo /dev/null)",
    "2>>/dev/null", "&>/dev/null", "2>/dev/null; rm app.py",
])
def test_only_exact_discard_redirection_is_shortcut(redirect):
    assert not safe_discard_redirect(redirect)


@pytest.mark.parametrize("command", [
    "find src -name '*.py' -type f",
    "find src -name '*.py' -type f 2>/dev/null | wc -l",
    "find src -name '*.py' -type f -exec wc -l {} + | sort -rn",
    "find -name '*.py' -type f",
    "rg -n 'Runtime' src",
    "rg --files src",
    "rg -g '*.py' 'Runtime' src",
    "grep -rn 'Runtime' src",
])
def test_readonly_code_queries_do_not_request_approval(repo, command):
    assert review_shell(command, repo, repo).action == "allow", command


@pytest.mark.parametrize("command", [
    "find src -delete",
    "find src -exec python script.py {} +",
    "find src -type f 2>../outside.txt | wc -l",
    "find src -type f | sort -o result.txt",
    "rg --pre 'python script.py' Runtime src",
    "rg --hidden Runtime .",
    "rg -n Runtime ../outside",
    "grep -f ../pattern.txt Runtime src",
    "grep -rn Runtime ../outside",
    "sort -o result.txt",
])
def test_unsupported_or_writing_forms_still_require_approval(repo, command):
    assert review_shell(command, repo, repo).action == "approve", command


@pytest.mark.parametrize("command", [
    "find src -type f | sudo id",
    "find src -type f -exec sudo id {} +",
    "find src -type f; rm -rf /",
])
def test_hard_deny_precedes_readonly_shortcuts(repo, command):
    assert review_shell(command, repo, repo).action == "deny", command


def test_find_accepts_canonical_repo_path(repo):
    absolute_repo_path = shlex.quote((repo / "src").as_posix())
    assert review_shell(f"find {absolute_repo_path} -name '*.py' -type f", repo, repo).action == "allow"


def test_policy_version_invalidates_existing_approval_ids():
    # The direct-edit Bash mutation guard changed review semantics, so
    # previously issued approvals must not remain valid under the new rules.
    assert POLICY_VERSION == "shell-gates-4"


def test_helpers_reject_workspace_escape(repo):
    assert not read_only_find(["../outside", "-type", "f"], repo, repo)
    assert not read_only_rg(["-n", "Runtime", "../outside"], repo, repo)
    assert not read_only_grep(["-rn", "Runtime", "../outside"], repo, repo)
