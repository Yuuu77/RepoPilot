from __future__ import annotations

import os
from pathlib import Path, PureWindowsPath

EXCLUDED = {".git", ".repopilot", "__pycache__", ".pytest_cache", "node_modules",
            ".venv", "venv", "build", "dist", ".mypy_cache", ".ruff_cache"}


def hidden_path(path: Path) -> bool:
    return any(part in EXCLUDED or part.startswith("pytest-of-")
               or (part.startswith(".env") and part != ".env.example")
               or part.endswith((".pem", ".key", ".p12")) for part in (p.casefold() for p in path.parts))


class Policy:
    def __init__(self, root: Path, mode: str = "ask", trust_tests: bool = False,
                 allow_shell: bool = False):
        self.root = root.resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("Repository must be a directory.")
        self.mode = mode
        self.trust_tests = trust_tests
        self.allow_shell = allow_shell

    def path(self, value: str) -> Path:
        if not value or "\x00" in value:
            raise PermissionError("Invalid repository path.")
        # Relative Windows paths also work under portable tests. Reject drives,
        # UNC, NT device paths and alternate data streams on every platform.
        win = PureWindowsPath(value)
        if win.drive or win.root or ":" in value or Path(value).is_absolute():
            raise PermissionError("Use a relative path inside the repository.")
        relative = Path(value.replace("\\", "/"))
        reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                    *(f"LPT{i}" for i in range(1, 10))}
        if any(part.endswith((".", " ")) or part.split(".")[0].upper() in reserved
               for part in relative.parts if part != "."):
            raise PermissionError("Reserved or ambiguous Windows path.")
        if ".." in relative.parts or hidden_path(relative):
            raise PermissionError("Excluded or escaping repository path.")
        target = self.root / relative
        cursor = self.root
        for part in relative.parts:
            cursor /= part
            if cursor.is_symlink() or (hasattr(cursor, "is_junction") and cursor.is_junction()):
                raise PermissionError("Symlinks and junctions are not supported.")
        resolved = target.resolve()
        if not resolved.is_relative_to(self.root):
            raise PermissionError("Path escapes repository.")
        return resolved

    def check(self, level: str, actor: str) -> None:
        if level == "shell" and (not self.allow_shell or self.mode == "read-only"):
            raise PermissionError("Bash requires --allow-shell and a non-read-only session.")
        if level == "human" and actor != "human":
            raise PermissionError("Approval can only come from a human CLI action.")
        if level in {"proposal", "human"} and self.mode == "read-only":
            raise PermissionError("Read-only mode forbids changes.")
        if level == "test" and (not self.trust_tests or self.mode == "read-only"):
            raise PermissionError("Tests execute code. Start with --trust-tests for a trusted repository.")

    def files(self, limit: int = 10000):
        count = 0
        for directory, dirs, names in os.walk(self.root, followlinks=False):
            dirs[:] = sorted(d for d in dirs if not hidden_path(Path(d))
                             and not (Path(directory) / d).is_symlink()
                             and not (hasattr(Path(directory) / d, "is_junction")
                                      and (Path(directory) / d).is_junction()))
            for name in sorted(names):
                relative = (Path(directory) / name).relative_to(self.root)
                try:
                    target = self.path(relative.as_posix())
                except PermissionError:
                    continue
                if not target.is_file():
                    continue
                count += 1
                if count > limit:
                    raise ValueError(f"Repository exceeds {limit} files; narrow the workspace.")
                yield target

    def read(self, value: str, max_bytes: int = 1_000_000) -> str:
        target = self.path(value)
        if target.stat().st_size > max_bytes:
            raise ValueError("File exceeds the read size limit.")
        return target.read_bytes().decode("utf-8")
