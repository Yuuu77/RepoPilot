from __future__ import annotations

import ast
import hashlib
from pathlib import Path

from pydantic import BaseModel


class Chunk(BaseModel):
    chunk_id: str
    path: str
    symbol: str
    start_line: int
    end_line: int
    kind: str
    content: str
    version: str


def chunk_file(path: str, text: str, version: str) -> list[Chunk]:
    lines = text.splitlines()
    spans: list[tuple[int, int, str, str]] = []
    if Path(path).suffix == ".py":
        try:
            tree = ast.parse(text)

            def visit(node: ast.AST, prefix: str = "") -> None:
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                        symbol = prefix + child.name
                        start = min([child.lineno] + [d.lineno for d in child.decorator_list])
                        spans.append((start, child.end_lineno or start, symbol, type(child).__name__))
                        visit(child, symbol + ".")
                    else:
                        visit(child, prefix)
            visit(tree)
        except SyntaxError:
            pass
        # Include imports/constants, and retain line sources even in broken files.
        spans.append((1, len(lines), "<module>", "module"))
    else:
        start, title = 1, "<document>"
        for i, line in enumerate(lines, 1):
            if line.startswith("#"):
                if i > start:
                    spans.append((start, i - 1, title, "markdown"))
                start, title = i, line.lstrip("# ")
        spans.append((start, len(lines), title, "markdown"))
    result = []
    for start, end, symbol, kind in spans:
        for first in range(start, end + 1, 100):
            last = min(first + 99, end)
            content = "\n".join(lines[first - 1:last])
            cid = hashlib.sha256(f"{path}:{symbol}:{first}:{version}".encode()).hexdigest()
            result.append(Chunk(chunk_id=cid, path=path, symbol=symbol, start_line=first,
                                end_line=last, kind=kind, content=content, version=version))
    return result
