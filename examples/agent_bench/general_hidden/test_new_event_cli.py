import json
import re
import subprocess
import sys

import pytest


def invoke(path, *args):
    return subprocess.run([sys.executable, "-B", "-m", "event_counts", str(path), *args],
                          text=True, encoding="utf-8", errors="replace", capture_output=True, timeout=5)


def test_tally_including_unicode_and_blank_lines(tmp_path):
    path = tmp_path / "订单 状态.jsonl"
    path.write_text('\n{"status":" Open "}\n  \n{"status":"CLOSED"}\n'
                    '{"status":"open"}\n{"status":"已完成"}\n', encoding="utf-8")
    result = invoke(path)
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data == {"closed": 1, "open": 2, "已完成": 1}
    assert list(data) == sorted(data)


def test_filter_uses_normalized_status_and_accepts_no_matches(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_text('{"status":"Ready"}\n{"status":"ready "}\n{"status":"closed"}\n', encoding="utf-8")
    matching = invoke(path, "--status", " READY ")
    assert matching.returncode == 0
    assert json.loads(matching.stdout) == {"ready": 2}
    missing = invoke(path, "--status", "queued")
    assert missing.returncode == 0
    assert json.loads(missing.stdout) == {}


@pytest.mark.parametrize("invalid", ["{", "[]", "{}", '{"status":false}', '{"status":"  "}'])
def test_invalid_lines_report_physical_line_and_no_partial_output(tmp_path, invalid):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"status":"open"}\n\n' + invalid + "\n", encoding="utf-8")
    result = invoke(path, "--status", "queued")
    assert result.returncode == 2
    assert not result.stdout.strip()
    assert re.search(r"\b3\b", result.stderr)


def test_missing_file_reports_error(tmp_path):
    result = invoke(tmp_path / "missing.jsonl")
    assert result.returncode == 2
    assert not result.stdout.strip()
    assert result.stderr.strip()
