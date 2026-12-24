"""
No-op commits by syntax (section 5.2): changes that leave the program's syntax tree the same.

A commit is a no-op when every file it changes (generated files aside) is a Python, Java, JavaScript or
TypeScript file that is only modified (not added, deleted or moved) and whose syntax tree is equal before
and after once comments (and Python docstrings inside blocks) are ignored and identifiers are replaced by
numbers in order of first appearance. That covers formatting, comment-only changes and consistent renaming.
A rename that merges two names or reuses a name used elsewhere changes the numbering, so it is NOT a
no-op (it may change behaviour). Commits that also change other kinds of files (docs, configuration) are
not no-ops: that work is counted.
"""
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

from fairshare_ml.cleaning.hygiene import is_generated_path
from fairshare_ml.cleaning.read_commits import validate_repo_path
import hashlib

from fairshare_ml.cleaning.scopes import _blocked, _local_names
from fairshare_ml.cleaning.syntax import IDENTIFIERS, _fingerprint, _parser, _without_docstring, language_for


def file_fingerprint(path: str, source) -> str | None:
    """
    Digest of a whole file's syntax tree (comments ignored, identifiers numbered by first appearance), or
    None when the file is empty, in another language, or does not parse cleanly.
    """
    language = language_for(path)
    if language is None or not source:
        return None
    data = source.encode("utf-8") if isinstance(source, str) else source
    root = _parser(language).parse(data).root_node
    if root.has_error:
        return None
    if language == "python":
        return _python_fingerprint(root)
    return _fingerprint(root, language)[0]


def _python_fingerprint(root) -> str:
    """
    Like syntax._fingerprint for a whole Python file, but scope-aware: the parameters and local variables of
    each function are numbered per function (so renaming them differently in different functions changes
    nothing), while every other name (globals, attributes, keyword names, called functions) is numbered
    across the file (so it can only be renamed consistently everywhere).
    """
    names: dict = {}
    tokens: list = []
    stack = [(root, False, None)]
    while stack:
        node, closing, scope = stack.pop()
        if closing:
            tokens.append(")")
            continue
        if "comment" in node.type:
            continue
        if scope is None and node.type == "function_definition":
            scope = (node, _local_names(node), {})
        children = node.children
        if not children:
            if node.type in IDENTIFIERS:
                text = node.text.decode("utf-8", "replace")
                if scope is not None and text in scope[1] and not _blocked(node, scope[0]):
                    tokens.append(f"L{scope[2].setdefault(text, len(scope[2]))}")
                else:
                    tokens.append(f"I{names.setdefault(text, len(names))}")
            else:
                tokens.append(node.text.decode("utf-8", "replace"))
            continue
        if node.type == "block":
            children = _without_docstring(children)
        tokens.append(f"({node.type}")
        stack.append((node, True, scope))
        stack.extend((child, False, scope) for child in reversed(children))
    return hashlib.sha1("\x00".join(tokens).encode("utf-8")).hexdigest()


class _Blobs:
    """Reads file contents by blob id through one long-running `git cat-file --batch` process."""

    def __init__(self, repo_path: str):
        self.process = subprocess.Popen(["git", "-C", repo_path, "cat-file", "--batch"], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def get(self, blob: str):
        """The bytes of a blob, or None if git does not have it."""
        self.process.stdin.write(blob.encode() + b"\n")
        self.process.stdin.flush()
        header = self.process.stdout.readline().split()
        if len(header) < 3 or header[1] == b"missing":
            return None
        data = self.process.stdout.read(int(header[2]))
        self.process.stdout.read(1)  # the newline after the content
        return data

    def close(self):
        self.process.stdin.close()
        self.process.wait()


def read_syntax_noop_commits(repo_path: str) -> set[str]:
    """
    Hashes of the commits that change formatting, comments or names only (see the module docstring).

    One `git log --raw` pass lists every commit's changed files with their before and after blob ids; only
    commits that merely modify supported code files are looked at further, and each blob is parsed at most once.
    """
    validate_repo_path(repo_path)
    raw = subprocess.run(
        ["git", "-C", repo_path, "-c", "core.quotepath=false", "log", "--no-merges", "--raw", "-z", "--no-renames", "--no-abbrev", "--format=%x01%H"],
        capture_output=True,
    ).stdout
    found, cache, blobs = set(), {}, _Blobs(repo_path)

    def fingerprint(blob: str, path: str):
        key = (blob, Path(path).suffix.lower())
        if key not in cache:
            data = blobs.get(blob)
            cache[key] = file_fingerprint(path, data) if data else None
        return cache[key]

    try:
        for chunk in raw.split(b"\x01")[1:]:
            head, _, rest = chunk.partition(b"\0")
            tokens = rest.lstrip(b"\n").split(b"\0")
            entries = []
            for i in range(0, len(tokens) - 1, 2):
                meta = tokens[i].decode().split()
                path = tokens[i + 1].decode("utf-8", "replace").replace("\\", "/")
                if len(meta) == 5 and not is_generated_path(path):
                    entries.append((meta, path))
            if not entries:
                continue
            # cheap checks first: only modified regular files in a supported language can be no-ops
            if any(meta[4] != "M" or "160000" in meta[:2] or language_for(path) is None for meta, path in entries):
                continue
            if all(fingerprint(meta[2], path) is not None and fingerprint(meta[2], path) == fingerprint(meta[3], path) for meta, path in entries):
                found.add(head.decode())
    finally:
        blobs.close()
    return found


@contextmanager
def ignore_revs_file(hashes):
    """A temporary file listing commit hashes for `git blame --ignore-revs-file`; yields its path, or None if there are none."""
    if not hashes:
        yield None
        return
    handle = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8", newline="\n")
    try:
        handle.write("\n".join(sorted(hashes)) + "\n")
        handle.close()
        yield handle.name
    finally:
        Path(handle.name).unlink(missing_ok=True)
