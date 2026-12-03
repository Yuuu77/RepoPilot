import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


TEST_MODULE = Path("tests/test_grace_regression.py")
SOURCE_MODULE = Path("parcelops/grace.py")
ORIGINAL = "0 <= elapsed_seconds <= minutes * 60"


@pytest.mark.parametrize(("expression", "expected"), [
    (ORIGINAL, 0),
    ("0 <= elapsed_seconds < minutes * 60", 1),
    ("abs(elapsed_seconds) <= minutes * 60", 1),
    ("0 < elapsed_seconds <= minutes * 60", 1),
    ("0 <= elapsed_seconds <= minutes * 60 + 1", 1),
])
def test_added_regression_tests_detect_each_mutation(tmp_path, expression, expected):
    assert TEST_MODULE.is_file(), "The requested regression tests are missing"
    candidate = tmp_path / "candidate"
    shutil.copytree(Path.cwd(), candidate, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    source_path = candidate / SOURCE_MODULE
    original = source_path.read_text(encoding="utf-8")
    assert original.count(ORIGINAL) == 1
    source_path.write_text(original.replace(ORIGINAL, expression), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(TEST_MODULE)],
        cwd=candidate, env={**os.environ, "PYTHONPATH": str(candidate), "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=8,
    )
    assert result.returncode == expected, result.stdout + result.stderr
