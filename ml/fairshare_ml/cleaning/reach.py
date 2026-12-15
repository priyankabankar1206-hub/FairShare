"""
Import graph and 'reach' (section 5.3): how many other files import a file.

Built with tree-sitter at the final commit (HEAD). Only imports between files of the repository
are kept: third-party packages are ignored. Known limits: Java classes in the same package use
each other without an import statement, so they are not seen; JavaScript/TypeScript imports that
are not relative ('@app/x', path aliases) are ignored; the graph is the HEAD graph, so a commit
is credited with the reach its files have in the final code.
"""
import posixpath
import subprocess

import pandas as pd

from fairshare_ml.cleaning.features import _text_files
from fairshare_ml.cleaning.hygiene import is_generated_path
from fairshare_ml.cleaning.read_commits import validate_repo_path
from fairshare_ml.cleaning.syntax import _parser, language_for

SCRIPT_EXTENSIONS = (".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx")


def _text(node) -> str:
    return node.text.decode("utf-8", "replace")


def _walk(root):
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(reversed(node.children))


def python_imports(source: bytes) -> list[tuple[int, str, list[str]]]:
    """(leading dots, dotted module, imported names) for each import in a Python file."""
    out = []
    for node in _walk(_parser("python").parse(source).root_node):
        if node.type == "import_statement":
            for child in node.named_children:
                target = child.child_by_field_name("name") if child.type == "aliased_import" else child
                if target is not None and target.type == "dotted_name":
                    out.append((0, _text(target), []))
        elif node.type == "import_from_statement":
            module = node.child_by_field_name("module_name")
            if module is None:
                continue
            text = _text(module)
            dots = len(text) - len(text.lstrip("."))
            names = [
                _text(child.child_by_field_name("name") if child.type == "aliased_import" else child)
                for child in node.named_children
                if child is not module and child.type in ("dotted_name", "aliased_import")
            ]
            out.append((dots, text.lstrip("."), names))
    return out


def script_imports(path: str, source: bytes) -> list[str]:
    """Relative module specifiers ('./a', '../b/c') imported or required by a JS/TS file."""
    specs = []
    for node in _walk(_parser(language_for(path)).parse(source).root_node):
        spec = None
        if node.type in ("import_statement", "export_statement"):
            spec = node.child_by_field_name("source")
        elif node.type == "call_expression":
            function = node.child_by_field_name("function")
            args = node.child_by_field_name("arguments")
            if function is not None and _text(function) == "require" and args is not None and args.named_children:
                spec = args.named_children[0]
        if spec is not None and spec.type == "string":
            value = _text(spec).strip("'\"`")
            if value.startswith("."):
                specs.append(value)
    return specs


def java_imports(source: bytes) -> list[tuple[str, bool]]:
    """(dotted name, wildcard) of each import in a Java file, 'static' dropped."""
    out = []
    for node in _walk(_parser("java").parse(source).root_node):
        if node.type == "import_declaration":
            name = next((c for c in node.named_children if c.type in ("scoped_identifier", "identifier")), None)
            if name is not None:
                out.append((_text(name), any(c.type == "asterisk" for c in node.named_children)))
    return out


def _ends_with(path_parts: list[str], wanted: list[str]) -> bool:
    return len(wanted) <= len(path_parts) and path_parts[len(path_parts) - len(wanted):] == wanted


def import_graph(repo_path: str) -> dict[str, set[str]]:
    """
    {file: set of repository files it imports} for every Python, Java and JS/TS file at HEAD.
    Every file is a key, even with no imports. Files never import themselves.
    """
    validate_repo_path(repo_path)
    files = [p for p in _text_files(repo_path) if language_for(p) and not is_generated_path(p)]
    known = set(files)
    py_parts = {p: p[:-3].split("/") for p in files if p.endswith(".py")}
    java_parts = {p: p[:-5].split("/") for p in files if p.endswith(".java")}
    graph: dict[str, set[str]] = {p: set() for p in files}

    for path in files:
        source = subprocess.run(
            ["git", "-C", repo_path, "show", f"HEAD:{path}"], capture_output=True
        ).stdout
        found: set[str] = set()
        language = language_for(path)
        folder = posixpath.dirname(path)

        if language == "python":
            for dots, module, names in python_imports(source):
                base = folder
                for _ in range(max(dots - 1, 0)):
                    base = posixpath.dirname(base)
                parts = ([p for p in base.split("/") if p] if dots else []) + [p for p in module.split(".") if p]
                for candidate in [parts] + [parts + [n] for n in names]:
                    if not candidate:
                        continue
                    for other, other_parts in py_parts.items():
                        exact = other_parts == candidate or other_parts == candidate + ["__init__"]
                        if exact or (not dots and _ends_with(other_parts, candidate)):
                            found.add(other)
        elif language == "java":
            for name, wildcard in java_imports(source):
                parts = name.split(".")
                options = [parts] if wildcard else [parts, parts[:-1]]
                for other, other_parts in java_parts.items():
                    for wanted in options:
                        if wildcard and other_parts[:-1][-len(wanted):] == wanted:
                            found.add(other)
                        elif not wildcard and wanted and _ends_with(other_parts, wanted):
                            found.add(other)
        else:
            for spec in script_imports(path, source):
                target = posixpath.normpath(posixpath.join(folder, spec))
                options = [target] + [target + ext for ext in SCRIPT_EXTENSIONS]
                options += [f"{target}/index{ext}" for ext in SCRIPT_EXTENSIONS]
                found.update(option for option in options if option in known)
        graph[path] = found - {path}
    return graph


def reach_by_file(graph: dict[str, set[str]]) -> dict[str, int]:
    """How many different files import each file."""
    counts = {path: 0 for path in graph}
    for imports in graph.values():
        for target in imports:
            counts[target] = counts.get(target, 0) + 1
    return counts


def commit_reach(file_changes: pd.DataFrame, reach: dict[str, int]) -> pd.Series:
    """
    Reach per commit (index = hash): the sum of reach over the distinct files it changed.
    Files that no longer exist at HEAD count 0.
    """
    changed = file_changes[["hash", "path"]].drop_duplicates()
    values = changed["path"].str.replace("\\", "/", regex=False).map(reach).fillna(0).astype(int)
    return values.groupby(changed["hash"]).sum().rename("reach")
