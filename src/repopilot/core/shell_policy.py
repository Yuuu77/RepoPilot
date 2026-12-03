from __future__ import annotations

import ast
import os
import posixpath
import re
import shlex
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Literal

from tree_sitter import Language, Parser
import tree_sitter_bash
from repopilot.core.permissions import hidden_path

POLICY_VERSION = "shell-gates-4"
READ_COMMANDS = {"pwd", "printf", "echo", "cat", "head", "tail", "wc", "ls", "dir",
                 "basename", "dirname", "true", "false", "exit", "sleep", "read"}
WRITE_COMMANDS = {"tee", "touch", "mkdir", "cp", "mv", "truncate"}


@dataclass(frozen=True)
class ShellDecision:
    action: Literal["allow", "approve", "deny"]
    reasons: tuple[str, ...] = ()


def literal(text: str) -> str | None:
    """Decode quoting without executing expansions or evaluating shell code."""
    try:
        if text.startswith("$'"):
            value = ast.literal_eval(text[1:])
            return value if isinstance(value, str) else None
        words = shlex.split(text[1:] if text.startswith('$"') else text, posix=True)
        return words[0] if len(words) == 1 else None
    except (SyntaxError, ValueError):
        return None


def walk(node):
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(current.named_children))


def command_name(word: str) -> str:
    return word.replace("\\", "/").rsplit("/", 1)[-1].casefold().removesuffix(".exe")


def unwrap(words: list[str]) -> list[str]:
    """Recognize common execution wrappers; uncertainty is approved, never ignored."""
    for _ in range(8):
        if not words:
            return []
        name = command_name(words[0])
        if name not in {"command", "builtin", "exec", "env", "nohup", "nice", "timeout", "stdbuf"}:
            return words
        rest = words[1:]
        if name == "command" and any(arg in {"-v", "-V"} for arg in rest):
            return ["true"]  # Querying a name does not execute it.
        if name == "env" and rest and rest[0] in {"-S", "--split-string"}:
            try:
                rest = shlex.split(rest[1]) + rest[2:]
            except (ValueError, IndexError):
                return words
        takes_value = {"-u", "--unset", "-C", "--chdir", "-n", "--adjustment", "-a", "-o", "-i", "-e"}
        while rest and (rest[0].startswith("-") or (name == "env" and "=" in rest[0])):
            option = rest.pop(0)
            if option == "--":
                break
            if option in takes_value and rest:
                rest.pop(0)
        if name == "timeout" and rest:
            rest.pop(0)  # Duration precedes the program.
        words = rest
    return words


def critical_root(value: str) -> bool:
    value = value.replace("\\", "/")
    normalized = posixpath.normpath(value)
    windows = PureWindowsPath(value)
    return (normalized in {"/", "//", "/*"} or bool(re.fullmatch(r"/[a-zA-Z]/?\*?", normalized))
            or bool(windows.drive and windows.root and not windows.parts[1:])
            or bool(re.fullmatch(r"[a-zA-Z]:/\*?", value)))


def outside_workspace(value: str, cwd: Path, root: Path) -> bool:
    if not value or any(char in value for char in "$`*?[]{}~"):
        return True
    if os.name == "nt" and re.match(r"^/[a-zA-Z]/", value):
        value = value[1].upper() + ":" + value[2:]
    if os.name != "nt" and PureWindowsPath(value).drive:
        return True
    try:
        target = Path(value)
        if not target.is_absolute():
            target = cwd / target
        resolved = target.resolve()
        return (not resolved.is_relative_to(root.resolve())
                or hidden_path(resolved.relative_to(root.resolve())))
    except (OSError, ValueError):
        return True


def safe_discard_redirect(source: str) -> bool:
    """Permit only literal stdout/stderr discard to Git Bash /dev/null.

    A redirect to any other path, a variable, process substitution or a
    dynamic expression must keep the normal write-review behavior.
    """
    return bool(re.fullmatch(r"\s*(?:[12])?>\s*/dev/null\s*", source))


def read_only_rg(arguments: list[str], cwd: Path, root: Path) -> bool:
    """Narrow ripgrep profile: searching or listing files, never preprocessors.

    Unknown flags (including --pre/--pre-glob, --hidden, and --no-ignore)
    always require approval rather than being silently treated as queries.
    """
    if not arguments:
        return False
    files_mode = False
    positional: list[str] = []
    end_options = False
    i = 0
    while i < len(arguments):
        arg = arguments[i]
        if not end_options and arg == "--":
            end_options = True
        elif not end_options and arg == "--files":
            files_mode = True
        elif not end_options and arg in {"-g", "--glob"}:
            if i + 1 >= len(arguments) or not arguments[i + 1]:
                return False
            i += 1
        elif not end_options and arg.startswith("--glob="):
            if not arg.split("=", 1)[1]:
                return False
        elif not end_options and (re.fullmatch(r"-[niFlwcqS]+", arg)
                                  or arg in {"--line-number", "--ignore-case", "--fixed-strings",
                                             "--files-with-matches", "--word-regexp", "--count",
                                             "--quiet", "--smart-case"}):
            pass
        elif not end_options and arg.startswith("-"):
            return False
        else:
            positional.append(arg)
        i += 1
    if files_mode:
        return all(not outside_workspace(path, cwd, root) for path in positional)
    if not positional:  # No search pattern was supplied.
        return False
    # First positional operand is the search pattern. Subsequent operands
    # are explicit input paths; absent paths means search the checked cwd.
    return all(not outside_workspace(path, cwd, root) for path in positional[1:])


def read_only_grep(arguments: list[str], cwd: Path, root: Path) -> bool:
    """Narrow grep profile with verified file operands and no extensions."""
    if not arguments:
        return False
    positional: list[str] = []
    end_options = False
    for arg in arguments:
        if not end_options and arg == "--":
            end_options = True
        elif not end_options and (re.fullmatch(r"-[niFElcrw]+", arg)
                                  or arg in {"--line-number", "--ignore-case", "--fixed-strings",
                                             "--extended-regexp", "--files-with-matches", "--count",
                                             "--recursive", "--word-regexp"}
                                  or (arg.startswith(("--include=", "--exclude=", "--exclude-dir="))
                                      and arg.split("=", 1)[1])):
            pass
        elif not end_options and arg.startswith("-"):
            return False
        else:
            positional.append(arg)
    if not positional:  # Pattern is required.
        return False
    return all(not outside_workspace(path, cwd, root) for path in positional[1:])


def read_only_find(arguments: list[str], cwd: Path, root: Path) -> bool:
    """Allow a small, explicit subset of GNU find expressions.

    Unknown options and actions (notably -delete, -execdir, -ok and
    -fprint) must never be inferred to be read-only. No -L traversal.
    """
    # GNU find without a path searches the current directory. The active cwd
    # has already been checked by the Bash tool; require that it remains in
    # the allowed workspace even for implicit roots.
    if outside_workspace(".", cwd, root):
        return False
    if not arguments:
        return True
    i = 0
    # Explicit roots still need full path and symlink checks.
    while i < len(arguments) and not arguments[i].startswith("-"):
        if arguments[i] in {"!", "(", ")", ","}:
            return False
        if outside_workspace(arguments[i], cwd, root):
            return False
        i += 1
    # With no explicit root GNU find uses '.', so continue to validate every
    # expression rather than treating all implicit-root invocations as unsafe.

    has_file_type = False
    while i < len(arguments):
        arg = arguments[i]
        if arg in {"-name", "-iname"}:
            if i + 1 >= len(arguments) or not arguments[i + 1]:
                return False
            i += 2
        elif arg == "-type":
            if i + 1 >= len(arguments) or arguments[i + 1] not in {"f", "d", "l"}:
                return False
            has_file_type = arguments[i + 1] == "f"
            i += 2
        elif arg in {"-maxdepth", "-mindepth"}:
            if (i + 1 >= len(arguments) or not arguments[i + 1].isdigit()
                    or int(arguments[i + 1]) > 128):
                return False
            i += 2
        elif arg in {"-print", "-print0"}:
            i += 1
        elif arg == "-exec":
            # Only this exact form is granted automatic execution.
            # `find` substitutes {} with paths from the checked roots.
            if not has_file_type or arguments[i:i + 5] != ["-exec", "wc", "-l", "{}", "+"]:
                return False
            i += 5
        else:
            return False
    return True


def find_embedded_commands(arguments: list[str]):
    """Extract find -exec/-ok children for the existing hard-deny review."""
    index = 0
    while index < len(arguments):
        if arguments[index] in {"-exec", "-execdir", "-ok", "-okdir"}:
            end = index + 1
            while end < len(arguments) and arguments[end] not in {"+", ";"}:
                end += 1
            if end > index + 1:
                yield arguments[index + 1:end]
            index = end
        index += 1


def read_only_sort(arguments: list[str], cwd: Path, root: Path) -> bool:
    """Allow numeric/reverse sorts of stdin or in-repository files only.

    Other switches (including -o, --output, --compress-program) are
    reviewed: sort is not universally read-only.
    """
    operands = False
    for arg in arguments:
        if arg == "--" and not operands:
            operands = True
            continue
        if not operands and (re.fullmatch(r"-[nr]+", arg) or arg in {"--numeric-sort", "--reverse"}):
            continue
        if arg == "-":  # stdin
            continue
        if not operands and arg.startswith("-"):
            return False
        if outside_workspace(arg, cwd, root):
            return False
    return True


def review_shell(command: str, cwd: Path, root: Path, depth: int = 0,
                 patch_only_files: bool = False) -> ShellDecision:
    """Review shell syntax. Direct edit mode requires Patch for known file writes.

    This is NOT an OS sandbox. Interpreters and scripts can have hidden side
    effects; only known file-mutating shell constructs are blocked here.
    """
    if depth > 4:
        return ShellDecision("deny", ("Nested shell depth exceeds deny-list review limit.",))
    tree = Parser(Language(tree_sitter_bash.language())).parse(command.encode("utf-8"))
    reasons: list[str] = []
    denied: list[str] = []
    has_auto_statistics_command = False
    has_file_redirect = False
    has_file_mutator = False
    if tree.root_node.has_error:
        reasons.append("Shell syntax could not be fully parsed.")
    for node in walk(tree.root_node):
        if node.type in {"variable_assignment", "function_definition", "expansion", "simple_expansion",
                         "command_substitution", "process_substitution", "arithmetic_expansion"}:
            reasons.append("Dynamic shell state or expansion requires review.")
        if node.type == "file_redirect":
            # /dev/null is a discard sink, not a regular file write. Accept
            # only this exact literal form; all other redirects keep review.
            if safe_discard_redirect(node.text.decode("utf-8", errors="replace")):
                continue
            destination = node.child_by_field_name("destination")
            operator = next((child.type for child in node.children if not child.is_named), "")
            if destination:
                value = literal(destination.text.decode())
                # >&2, >&- and <&0 are descriptor operations, not file IO.
                descriptor = operator in {">&", "<&"} and (destination.type == "number" or value == "-")
                if patch_only_files and operator in {">", ">>", ">|", "&>", "&>>", "<>", ">&"} and not descriptor:
                    denied.append("Direct Bash file redirection is not undoable; use write_file/edit_file/generate_patch.")
                if not descriptor:
                    has_file_redirect = True
                if operator in {">", ">>", ">|", "&>", "&>>", "<>", ">&"} and not descriptor:
                    if value is None or outside_workspace(value, cwd, root):
                        reasons.append("Redirection may write outside the workspace.")
        if node.type != "command":
            continue
        name_node = node.child_by_field_name("name")
        if not name_node:
            reasons.append("Unresolved command name.")
            continue
        parts = [name_node, *node.children_by_field_name("argument")]
        values = [literal(part.text.decode()) for part in parts]
        if any(value is None for value in values):
            # Preserve the root-deletion gate when substitutions prevent fully
            # resolving operands (e.g. rm -rf $(printf /)).
            if values and values[0] and command_name(values[0]) == "rm":
                if patch_only_files:
                    denied.append("Bash rm is not undoable. Use delete_file or generate_patch instead.")
                flags = "".join(v[1:] for v in values[1:] if v and v.startswith("-") and not v.startswith("--"))
                if ("r" in flags or "R" in flags or "--recursive" in values) and ("f" in flags or "--force" in values):
                    denied.append("Forced recursive deletion with an unresolved target is forbidden.")
            reasons.append("Command arguments cannot be resolved statically.")
            continue
        original_name = command_name(values[0])
        if original_name in {"env", "nice", "timeout", "stdbuf", "nohup"}:
            reasons.append("Execution wrapper or environment changes require context review.")
        words = unwrap(values)
        if not words:
            continue
        name = command_name(words[0])
        arguments = words[1:]
        dynamic_arguments = any(child.type in {"expansion", "simple_expansion", "command_substitution", "process_substitution"}
                                for part in parts[1:] for child in walk(part))
        if name == "sudo":
            denied.append("sudo is forbidden.")
        elif name == "rm":
            if patch_only_files:
                denied.append("Bash rm is not undoable. Use delete_file or generate_patch instead.")
            targets = [arg for arg in arguments if not arg.startswith("-")]
            if any(critical_root(target) for target in targets) or "--no-preserve-root" in arguments:
                denied.append("Deleting a filesystem root is forbidden.")
            elif dynamic_arguments:
                flags = "".join(arg[1:] for arg in arguments if arg.startswith("-") and not arg.startswith("--"))
                if ("r" in flags or "R" in flags or "--recursive" in arguments) and ("f" in flags or "--force" in arguments):
                    denied.append("Forced recursive deletion with an unresolved target is forbidden.")
                else:
                    reasons.append("File deletion requires human approval.")
            else:
                reasons.append("File deletion requires human approval.")
        elif name == "eval":
            reasons.append("eval requires human approval.")
            nested = review_shell(" ".join(arguments), cwd, root, depth + 1, patch_only_files=patch_only_files)
            if nested.action == "deny":
                denied.extend(nested.reasons)
        elif name in {"bash", "sh", "dash", "zsh"}:
            reasons.append("Nested shell execution requires human approval.")
            script_index = next((i + 1 for i, arg in enumerate(arguments) if arg == "-c" or
                                 (arg.startswith("-") and not arg.startswith("--") and "c" in arg[1:])), None)
            if script_index is not None and script_index < len(arguments):
                nested = review_shell(arguments[script_index], cwd, root, depth + 1, patch_only_files=patch_only_files)
                if nested.action == "deny":
                    denied.extend(nested.reasons)
            if node.parent and node.parent.type == "pipeline":
                previous = node.prev_named_sibling
                if previous and previous.type == "command":
                    producer = previous.child_by_field_name("name")
                    producer_args = [literal(p.text.decode()) for p in previous.children_by_field_name("argument")]
                    script = None
                    if producer and producer.text.decode() == "echo" and all(p is not None for p in producer_args):
                        script = " ".join(producer_args)
                    elif producer and producer.text.decode() == "printf" and all(p is not None for p in producer_args):
                        if len(producer_args) == 1:
                            script = producer_args[0].replace("\\n", "\n")
                        elif producer_args and producer_args[0] == "%s":
                            script = "".join(producer_args[1:])
                    if script is not None:
                        nested = review_shell(script, cwd, root, depth + 1, patch_only_files=patch_only_files)
                        if nested.action == "deny":
                            denied.extend(nested.reasons)
            # Here-documents passed to a shell are executable source, not plain data.
            parent = node.parent
            if parent and parent.type == "redirected_statement":
                for child in walk(parent):
                    if child.type == "heredoc_body":
                        nested = review_shell(child.text.decode(), cwd, root, depth + 1, patch_only_files=patch_only_files)
                        if nested.action == "deny":
                            denied.extend(nested.reasons)
        elif name == "find":
            # A path-qualified executable may be a different program that
            # merely happens to be named 'find'. Do not auto-trust it.
            if words[0] != "find" or not read_only_find(arguments, cwd, root):
                reasons.append("find executable or expression is not in the reviewed read-only subset.")
            else:
                has_auto_statistics_command = True
            # A dangerous operation inside find -exec must still be denied,
            # even though most such expressions require human approval.
            for child in find_embedded_commands(arguments):
                nested = review_shell(shlex.join(child), cwd, root, depth + 1, patch_only_files=patch_only_files)
                if nested.action == "deny":
                    denied.extend(nested.reasons)
        elif name == "sort":
            if words[0] != "sort" or not read_only_sort(arguments, cwd, root):
                reasons.append("sort executable or arguments need review (output, path, or unknown option).")
            else:
                has_auto_statistics_command = True
        elif name in {"rg", "grep"}:
            reviewer = read_only_rg if name == "rg" else read_only_grep
            if words[0] != name or not reviewer(arguments, cwd, root):
                reasons.append(f"{name} executable or arguments are outside the reviewed read-only subset.")
        elif name in WRITE_COMMANDS:
            # mkdir changes directory structure but is not a direct file-content edit.
            if patch_only_files and name != "mkdir":
                denied.append(f"Bash {name} can change files without an undo checkpoint; use Patch tools.")
            has_file_mutator = True
            paths = [arg for arg in arguments if not arg.startswith("-")]
            if any(outside_workspace(path, cwd, root) for path in paths):
                reasons.append("File command may modify paths outside the workspace.")
        elif name == "sed" and patch_only_files and any(
                opt == "-i" or (opt.startswith("-i") and not opt.startswith("--"))
                or opt == "--in-place" or opt.startswith("--in-place=") for opt in arguments):
            denied.append("Bash sed -i edits are not undoable; use edit_file or generate_patch.")
        elif name == "cd":
            reasons.append("Working-directory changes require context review.")
        elif name in {"cat", "head", "tail", "wc", "ls", "dir"}:
            # wc --files0-from reads an arbitrary list of paths; positional
            # path checks do not establish which files it will touch.
            if name == "wc" and any(a.startswith("--files0-from") for a in arguments):
                reasons.append("wc --files0-from requires review of the file list.")
            paths = [arg for arg in arguments if not arg.startswith("-")]
            if any(outside_workspace(path, cwd, root) for path in paths):
                reasons.append("Reading outside the workspace or protected files requires review.")
        elif name not in READ_COMMANDS:
            # Interpreters, scripts, Git, package managers and unrecognized programs
            # can perform arbitrary writes. Do not assume they are read-only.
            reasons.append(f"Program '{name}' may perform sensitive operations.")
            if any(command_name(arg) == "sudo" for arg in arguments):
                denied.append("A wrapped sudo invocation is forbidden.")
    # A read-only find/sort shortcut must not accidentally make a formerly
    # reviewed script writable through redirection or tee/cp/mv/etc.
    if has_auto_statistics_command and (has_file_redirect or has_file_mutator):
        reasons.append("find/sort read-only shortcut does not cover redirections or file-writing commands.")
    if denied:
        return ShellDecision("deny", tuple(dict.fromkeys(denied)))
    if reasons:
        return ShellDecision("approve", tuple(dict.fromkeys(reasons)))
    return ShellDecision("allow")
