from __future__ import annotations

import asyncio
import importlib.metadata
import json
import os
import shutil
import sys
from pathlib import Path

import typer
from rich.console import Console

from repopilot.cli.renderer import Renderer
from repopilot.cli.repl import repl
from repopilot.config import Settings
from repopilot.core.runtime import Runtime
from repopilot.storage.database import SessionStore

app = typer.Typer(invoke_without_command=True, no_args_is_help=False,
                  help="RepoPilot: CLI-first coding agent. Install in an activated Conda environment.")


def setup(repo: Path, state_dir: Path | None) -> Settings:
    settings = Settings.load()
    if state_dir:
        settings.state_dir = state_dir.resolve()
    return settings


def launch(repo: Path, mode: str, permission: str, trust_tests: bool,
           resume: str | None, state_dir: Path | None, allow_shell: bool = False) -> None:
    if mode != "single" or permission not in {"read-only", "ask", "trusted"}:
        raise typer.BadParameter("--mode single; --permission read-only|ask|trusted")
    renderer = Renderer()
    runtime = Runtime(repo, setup(repo, state_dir), mode, permission, trust_tests,
                      listener=renderer.event, session_id=resume, allow_shell=allow_shell)
    asyncio.run(repl(runtime, renderer))


@app.callback()
def callback(ctx: typer.Context, allow_shell: bool = typer.Option(True, help="Enable reviewed Bash for default chat.")):
    if ctx.invoked_subcommand is None:
        launch(Path.cwd(), "single", "ask", False, None, None, allow_shell)


@app.command()
def chat(repo: Path = typer.Option(Path("."), exists=True, file_okay=False),
         mode: str = "single", permission: str = "ask", trust_tests: bool = False,
         resume: str | None = None, state_dir: Path | None = None,
         allow_shell: bool = typer.Option(True, help="Enable reviewed Bash; sensitive commands require approval.")):
    """Start persistent interactive chat; --trust-tests authorizes trusted test code."""
    launch(repo, mode, permission, trust_tests, resume, state_dir, allow_shell)


@app.command()
def run(task: str, repo: Path = typer.Option(Path("."), exists=True, file_okay=False),
        mode: str = "single", permission: str = "ask", trust_tests: bool = False,
        json_output: bool = typer.Option(False, "--json"), state_dir: Path | None = None,
        allow_shell: bool = typer.Option(True, help="Enable reviewed Bash; sensitive commands require approval.")):
    """Run once. Exit codes: 0 completed, 1 error, 3 approval, 4 verification, 130 cancelled."""
    if mode != "single" or permission not in {"read-only", "ask", "trusted"}:
        raise typer.BadParameter("--mode single; --permission read-only|ask|trusted")
    renderer = Renderer()
    runtime = Runtime(repo, setup(repo, state_dir), mode, permission, trust_tests,
                      listener=None if json_output else renderer.event, allow_shell=allow_shell)

    async def execute():
        try:
            return await runtime.run(task)
        finally:
            renderer.close()
            await runtime.close()
    result = asyncio.run(execute())
    if json_output:
        typer.echo(result.model_dump_json())
    else:
        renderer.result(result)
    raise typer.Exit(result.exit_code)


@app.command()
def doctor(repo: Path = typer.Option(Path("."), exists=True, file_okay=False),
           state_dir: Path | None = None):
    """Inspect local configuration without installing packages or printing credentials."""
    settings = setup(repo, state_dir)
    from repopilot.tools.shell_tools import resolve_bash
    try:
        bash_path, bash_error = resolve_bash(settings.bash_path), None
    except (FileNotFoundError, ValueError) as error:
        bash_path, bash_error = None, str(error)
    dependencies = {}
    for name in ("typer", "prompt-toolkit", "rich", "openai", "httpx", "python-dotenv", "pydantic", "chromadb", "rank-bm25", "pytest", "tree-sitter", "tree-sitter-bash"):
        try:
            dependencies[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            dependencies[name] = "missing"
    prefix = os.environ.get("CONDA_PREFIX")
    state_parent = settings.state_dir.resolve()
    while not state_parent.exists() and state_parent.parent != state_parent:
        state_parent = state_parent.parent
    conda_ok = bool(prefix and os.environ.get("CONDA_DEFAULT_ENV") == "repopilot"
                    and Path(sys.executable).resolve().is_relative_to(Path(prefix).resolve()))
    data = {"python": sys.executable, "python_version": sys.version.split()[0],
            "python_311": sys.version_info[:2] == (3, 11),
            "platform": sys.platform, "target_windows": sys.platform == "win32",
            "bash": bash_path, "bash_error": bash_error,
            "conda_repopilot_active": conda_ok, "git": shutil.which("git"),
            "model": settings.model or "unconfigured", "api_key_configured": bool(settings.api_key.get_secret_value()),
            "embedding_model": settings.embedding_model or "BM25 fallback", "dependencies": dependencies,
            "repo_readable": os.access(repo, os.R_OK), "repo_writable": os.access(repo, os.W_OK),
            "state_dir": str(settings.state_dir),
            "state_parent_readable": os.access(state_parent, os.R_OK),
            "state_parent_writable": os.access(state_parent, os.W_OK),
            "guidance": "尚未在目标环境验证" if sys.platform != "win32" or not conda_ok else "Conda environment detected; validate chat and tests on this machine."}
    Console().print_json(data=data)
    if not conda_ok:
        typer.echo("Activate Conda environment: conda activate repopilot (Anaconda Prompt if PowerShell activation is unavailable).")
    if not settings.model or not settings.api_key.get_secret_value():
        typer.echo("Configure .env before using the live model. Local unit tests do not require an API key.")
    if not data["git"] or "missing" in dependencies.values():
        raise typer.Exit(1)


@app.command()
def index(repo: Path = typer.Option(Path("."), exists=True, file_okay=False), state_dir: Path | None = None):
    """Create or update repository-specific AST/document retrieval index."""
    runtime = Runtime(repo, setup(repo, state_dir))

    async def execute():
        try:
            return await runtime.index.build()
        finally:
            await runtime.close()
    typer.echo(json.dumps(asyncio.run(execute()), ensure_ascii=False))


@app.command()
def evaluate(suite: Path = typer.Option(..., exists=True, dir_okay=False),
             output: Path = typer.Option(...), mode: str = "single", feedback: str = "retry",
             approve_patches: bool = False, trust_tests: bool = False):
    """Run real model benchmarks in copies; opt in to automated patch approvals."""
    from repopilot.evaluation.runner import run_suite
    if mode != "single":
        raise typer.BadParameter("--mode single is the only supported mode.")
    modes = [mode]
    settings = Settings.load()
    result = asyncio.run(run_suite(suite.resolve(), output.resolve(), settings, modes,
                                    approve_patches, trust_tests, feedback))
    typer.echo(json.dumps(result["summary"], ensure_ascii=False, indent=2))


@app.command("evaluate-rag")
def evaluate_rag(queries: Path = typer.Option(..., exists=True, dir_okay=False),
                 output: Path = typer.Option(...),
                 repo: Path = typer.Option(Path("."), exists=True, file_okay=False),
                 state_dir: Path | None = None):
    """Compare literal code search, dense and hybrid retrieval without inventing scores."""
    from repopilot.evaluation.runner import RetrievalQuery, evaluate_retrieval
    runtime = Runtime(repo, setup(repo, state_dir))

    async def execute():
        try:
            items = [RetrievalQuery.model_validate(q) for q in json.loads(queries.read_text(encoding="utf-8"))]
            return await evaluate_retrieval(runtime, items)
        finally:
            await runtime.close()
    records = asyncio.run(execute())
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    typer.echo(str(output))


@app.command("check-worker-suite")
def check_worker_suite(suite: Path = typer.Option(..., exists=True, dir_okay=False)):
    """Validate fixture paths and held-out test isolation without model calls."""
    from repopilot.evaluation.worker_runner import load_suite
    definition, _ = load_suite(suite)
    typer.echo(json.dumps({"valid": True, "tasks": len(definition.tasks),
                           "ids": [t.task_id for t in definition.tasks]},
                          ensure_ascii=False, indent=2))


@app.command("evaluate-workers")
def evaluate_workers(
        suite: Path = typer.Option(..., exists=True, dir_okay=False),
        output: Path = typer.Option(..., help="Fresh directory; must not exist."),
        strategies: str = typer.Option("single,worker_sequential,worker_parallel",
                                      help="single,worker_sequential,worker_parallel,worker_auto or a subset"),
        runs: int = typer.Option(1, min=1, max=10),
        seed: int = typer.Option(42),
        approve_patches: bool = typer.Option(False, help="Approve allowlisted Patches in COPIED repos."),
        trust_tests: bool = typer.Option(False, help="Execute trusted fixture Python code."),
        hidden_test_timeout: float = typer.Option(30.0, min=1, max=180)):
    """Run the live model benchmark with isolated worktrees and held-out tests.

    NOT an OS sandbox. Only evaluate trusted suite repositories.
    """
    from repopilot.evaluation.worker_runner import run_worker_eval
    result = asyncio.run(run_worker_eval(
        suite_path=suite, output=output, settings=Settings.load(),
        strategies=tuple(s.strip() for s in strategies.split(",")),
        runs=runs, seed=seed, approve_patches=approve_patches,
        trust_tests=trust_tests, hidden_test_timeout=hidden_test_timeout))
    typer.echo(json.dumps({"output": str(output.resolve()),
                           "summary": result["summary"], "bad_cases": len(result["bad_cases"])},
                          ensure_ascii=False, indent=2))


@app.command("evaluate-memory")
def evaluate_memory(
        corpus: Path = typer.Option(..., exists=True, dir_okay=False,
                                    help="Fixed labeled Memory corpus JSON."),
        queries: Path = typer.Option(..., exists=True, dir_okay=False,
                                     help="50-query ground-truth retrieval suite."),
        output: Path = typer.Option(..., help="New isolated output directory; must not exist."),
        top_k: int = typer.Option(4, min=1, max=10, help="Top-K for all strategies."),
        with_agent: bool = typer.Option(False, help="Also call the live Agent LLM (API cost)."),
        agent_tasks: Path | None = typer.Option(None, exists=True, dir_okay=False,
                                               help="Labeled cross-session Agent tasks."),
        with_consolidation: bool = typer.Option(False, help="Also call live LLM consolidation (API cost)."),
        consolidation_cases: Path | None = typer.Option(None, exists=True, dir_okay=False,
                                                       help="Labeled memory-relation cases.")):
    """Compare BM25 / Dense / Hybrid on isolated records; optional live Agent/LLM eval.

    Nothing in your existing --state-dir or chat history is ever read or changed.
    Dense/Hybrid scores are N/A when the embedding backend is unavailable.
    """
    from repopilot.evaluation.memory_runner import run_memory_eval
    settings = Settings.load()
    report = asyncio.run(run_memory_eval(
        corpus_path=corpus.resolve(), queries_path=queries.resolve(),
        output=output.resolve(), settings=settings, k=top_k,
        agent_tasks_path=agent_tasks.resolve() if agent_tasks else None,
        consolidation_cases_path=consolidation_cases.resolve() if consolidation_cases else None,
        with_agent=with_agent, with_consolidation=with_consolidation))
    typer.echo(json.dumps({
        "output": str(output.resolve()), "retrieval_summary": report["retrieval_summary"],
        "agent_summary": report.get("agent_summary"),
        "consolidation_summary": report.get("consolidation_summary"),
    }, ensure_ascii=False, indent=2))


@app.command()
def sessions(state_dir: Path | None = None):
    """List saved sessions."""
    settings = setup(Path.cwd(), state_dir)
    store = SessionStore(settings.state_dir)
    try:
        typer.echo(json.dumps(store.list(), ensure_ascii=False, indent=2))
    finally:
        store.close()


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        app()
    except (ValueError, PermissionError, OSError) as error:
        typer.echo(f"RepoPilot: {error}", err=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
