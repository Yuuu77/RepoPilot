from zipfile import ZipFile

from repopilot.evaluation.public_rag_eval import code_scores, stage_snapshot
from repopilot.evaluation.rag_rerank_eval import code_labels, evidence_scores, paired, summarize
from repopilot.rag.chunker import Chunk


def test_code_multiple_evidence_does_not_count_repeated_overlap():
    def chunk(path, first, last):
        return Chunk(chunk_id=f"{path}-{first}", path=path, symbol="symbol",
                     start_line=first, end_line=last, kind="example",
                     content="fixture", version="v1")

    gold = [chunk("a.py", 11, 16), chunk("b.py", 5, 8)]
    ranked = [
        chunk("a.py", 1, 50), chunk("a.py", 11, 16), chunk("b.py", 6, 8),
        chunk("b.py", 5, 8),
    ]
    hits = [code_labels(candidate.model_dump(), gold) for candidate in ranked]
    scores = evidence_scores(hits, {0, 1}, 3, mrr_cutoff=10)
    assert hits == [{0}, {0}, set(), {1}]
    assert scores["recall"] == 0.5
    assert scores["complete"] == 0
    assert scores["unavailable_evidence"] == 0


def test_paired_abstention_excludes_errors_and_counts_lower_as_better():
    rows = [
        {"arms": {"base": {"scores": {"false_recall": 1}},
                  "test": {"scores": {"false_recall": 0}}}},
        {"arms": {"base": {"scores": {"false_recall": 1}},
                  "test": {"error": "API unavailable"}}},
    ]
    result = paired(rows, "base", "test", "false_recall")
    assert result["queries"] == 1
    assert result["delta"] == -1
    assert (result["wins"], result["ties"], result["losses"]) == (1, 0, 0)


def test_valid_empty_uses_all_unanswerable_questions_as_denominator():
    rows = [
        {"gold": [], "arms": {"gate": {"scores": {"false_recall": 0}}}},
        {"gold": [], "arms": {"gate": {"scores": {"false_recall": 1}}}},
        {"gold": [], "arms": {"gate": {"error": "TimeoutError"}}},
        {"gold": ["fact"], "arms": {"gate": {"scores": {"recall": 1, "false_recall": None}}}},
    ]
    result = summarize(rows, "gate")
    assert result["valid_empty_count"] == 1
    assert result["valid_empty_denominator"] == 3
    assert result["negative_errors"] == 1
    assert result["false_recall_count"] == 1
    assert result["false_recall_denominator"] == 2


def test_contextbench_distinguishes_file_hits_and_deduplicates_lines():
    chunks = [
        {"path": "src.py", "start_line": 1, "end_line": 3},
        {"path": "src.py", "start_line": 5, "end_line": 7},
        {"path": "src.py", "start_line": 6, "end_line": 8},
    ]
    scores = code_scores(chunks, {("src.py", 6), ("src.py", 7), ("src.py", 9)})
    assert scores["file_recall"] == 1
    assert scores["hit1"] == 0
    assert scores["mrr10"] == 0.5
    assert scores["recall"] == 2 / 3
    assert scores["line_precision"] == 2 / 7


def test_contextbench_stages_python_files_only(tmp_path):
    snapshot = tmp_path / "repo.zip"
    with ZipFile(snapshot, "w") as archive:
        archive.writestr("repo/src/app.py", "def process():\n    return 1\n")
        archive.writestr("repo/src/tool.js", "export const value = 1;\n")
        archive.writestr("repo/README.md", "# Overview\n")
    policy = stage_snapshot(snapshot, tmp_path / "staged")
    assert [path.relative_to(policy.root).as_posix() for path in policy.files()] == ["src/app.py"]
