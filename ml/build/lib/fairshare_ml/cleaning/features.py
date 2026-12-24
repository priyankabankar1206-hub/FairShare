import re
import subprocess
from collections import Counter
from pathlib import Path

import pandas as pd
from pydriller import Repository
from fairshare_ml.cleaning.noop import ignore_revs_file, read_syntax_noop_commits

from fairshare_ml.cleaning.hygiene import flag_commits, is_generated_path
from fairshare_ml.cleaning.read_commits import (
    FILE_CHANGE_COLUMNS,
    read_commits,
    read_file_changes,
    read_whitespace_only_commits,
    validate_repo_path,
)
from fairshare_ml.cleaning.syntax import language_for, parse_functions

KINDS = ("code", "test", "doc")

FEATURE_COLUMNS = [
    "hash", "author_email", "flag",
    "code_lines", "test_lines", "doc_lines",
    "complexity_delta",
    "surviving_code", "surviving_test", "surviving_doc",
    "duplicate_lines",
    "survival",
]

DOC_SUFFIXES = (".md", ".rst", ".adoc")
DOC_FOLDERS = {"docs", "doc"}
TEST_FOLDERS = {"test", "tests", "__tests__", "spec", "specs"}
TEST_ENDINGS = (
    "_test.py", ".test.js", ".test.ts", ".test.jsx", ".test.tsx",
    ".spec.js", ".spec.ts", "_test.dart", "_test.go",
)

_BLAME_HEADER = re.compile(r"^([0-9a-f]{40}) \d+ \d+")


def is_doc_path(path: str) -> bool:
    """True for Markdown/reStructuredText/AsciiDoc files and anything in docs/."""
    parts = path.lower().replace("\\", "/").split("/")
    return parts[-1].endswith(DOC_SUFFIXES) or any(p in DOC_FOLDERS for p in parts[:-1])


def is_test_path(path: str) -> bool:
    """True for files in a tests folder or named like a test (test_x.py, x.spec.ts, XTest.java)."""
    parts = path.replace("\\", "/").split("/")
    name, folders = parts[-1], [p.lower() for p in parts[:-1]]
    return (
        any(f in TEST_FOLDERS for f in folders)
        or name.lower().startswith("test_")
        or name.lower().endswith(TEST_ENDINGS)
        or name.endswith(("Test.java", "Tests.java"))
    )


def file_kind(path: str) -> str:
    """'generated', 'doc', 'test' or 'code' (checked in that order)."""
    if is_generated_path(path):
        return "generated"
    if is_doc_path(path):
        return "doc"
    if is_test_path(path):
        return "test"
    return "code"


def read_complexity(repo_path: str) -> list[dict]:
    """
    One row per changed file: how much the file's cyclomatic complexity
    changed in that commit (keys: hash, path, complexity_delta).

    Complexity is the sum over all functions in the file, after the commit
    minus before it, measured by Lizard (through PyDriller) for the languages
    it understands, such as Python, Java and JavaScript/TypeScript. Other
    files give 0. Removing code gives a negative number.
    """
    validate_repo_path(repo_path)
    return [
        {
            "hash": commit.hash,
            "path": Path(changed.new_path or changed.old_path).as_posix(),
            "complexity_delta": sum(m.complexity for m in changed.methods)
            - sum(m.complexity for m in changed.methods_before),
        }
        for commit in Repository(repo_path).traverse_commits()
        for changed in commit.modified_files
    ]


def _text_files(repo_path: str) -> list[str]:
    """Tracked files that are text. Binary files are skipped: blame would count fake lines."""
    out = subprocess.run(
        ["git", "-C", repo_path, "ls-files", "--eol", "-z"],
        capture_output=True, check=True,
    )
    files = []
    for record in out.stdout.decode("utf-8", "replace").split("\0"):
        info, _, path = record.partition("\t")
        if path and not info.startswith("i/-text"):
            files.append(path)
    return files


def _blame_lines(repo_path: str, path: str, ignore_file: str | None = None) -> list[tuple[str, str]]:
    """
    (commit, text) for every line of a file at HEAD, in order. Empty if blame fails.

    ignore_file - a file of commit hashes whose changes blame must look through (git 2.23 or newer):
    lines they only reformatted or renamed stay with the person who wrote them.
    """
    ignore = ["--ignore-revs-file", ignore_file] if ignore_file else []
    blame = subprocess.run(
        ["git", "-C", repo_path, "blame", "-w", *ignore, "--line-porcelain", "HEAD", "--", path],
        capture_output=True,
    )
    if blame.returncode != 0:
        return []
    rows, sha = [], ""
    for line in blame.stdout.decode("utf-8", "replace").split("\n"):
        match = _BLAME_HEADER.match(line)
        if match:
            sha = match.group(1)
        elif line.startswith("\t"):
            rows.append((sha, line[1:]))
    return rows


def read_survival(repo_path: str, ignore_commits=frozenset()) -> pd.DataFrame:
    """
    Which commit wrote each line that is still in the final code (HEAD).

    Returns one row per (commit, kind of file) with 'surviving_lines'
    (columns: hash, kind, surviving_lines). Generated and binary files are
    skipped. Blame ignores whitespace changes (-w), so re-indenting a line
    does not move it to a new owner, and it looks through `ignore_commits`
    (the no-op commits), so renamed or re-commented lines keep their writer.
    """
    validate_repo_path(repo_path)

    counts: Counter = Counter()
    with ignore_revs_file(ignore_commits) as ignore:
        for path in _text_files(repo_path):
            if is_generated_path(path):
                continue
            kind = file_kind(path)
            counts.update((sha, kind) for sha, _ in _blame_lines(repo_path, path, ignore))

    rows = [{"hash": h, "kind": k, "surviving_lines": n} for (h, k), n in counts.items()]
    return pd.DataFrame(rows, columns=["hash", "kind", "surviving_lines"])


def read_duplicates(repo_path: str, order: dict, ignore_commits=frozenset()) -> pd.DataFrame:
    """
    Lines at HEAD that sit inside a copy of a function written earlier.

    Functions are compared by syntax fingerprint (see syntax.py), so renamed
    variables, new comments and reformatting do not hide a copy; functions
    under MIN_NODES syntax nodes are too small to count. Of identical functions
    the earliest, judged by the commit that wrote its first line, is the
    original and keeps its credit. Every other copy is a duplicate.

    `order` maps each commit hash to its position in history (oldest first).
    Returns one row per (commit, kind of file): hash, kind, duplicate_lines.
    """
    validate_repo_path(repo_path)

    files, copies = {}, []
    with ignore_revs_file(ignore_commits) as ignore:
        for path in _text_files(repo_path):
            if is_generated_path(path) or language_for(path) is None:
                continue
            rows = _blame_lines(repo_path, path, ignore)
            files[path] = rows
            for span in parse_functions(path, "\n".join(text for _, text in rows)):
                rank = min(order.get(sha, len(order)) for sha, _ in rows[span.start - 1:span.end])
                copies.append((span.digest, (rank, path, span.start), span))

    original: dict = {}
    for digest, key, _ in copies:
        original[digest] = min(key, original.get(digest, key))

    duplicated: dict = {}
    for digest, key, span in copies:
        if key != original[digest]:
            duplicated.setdefault(key[1], set()).update(range(span.start - 1, span.end))

    counts: Counter = Counter()
    for path, line_numbers in duplicated.items():
        kind = file_kind(path)
        counts.update((files[path][i][0], kind) for i in line_numbers)

    rows = [{"hash": h, "kind": k, "duplicate_lines": n} for (h, k), n in counts.items()]
    return pd.DataFrame(rows, columns=["hash", "kind", "duplicate_lines"])


def _sum_by_kind(rows: pd.DataFrame, value: str) -> pd.DataFrame:
    """Sum `value` per commit and kind. Index = hash, one column per kind (0 if none)."""
    if rows.empty:
        return pd.DataFrame(columns=list(KINDS), dtype=int)
    summed = rows.groupby(["hash", "kind"])[value].sum()
    return summed.unstack(fill_value=0).reindex(columns=list(KINDS), fill_value=0)


def build_features(
    flagged: pd.DataFrame,
    file_changes: pd.DataFrame,
    complexity: pd.DataFrame,
    survival: pd.DataFrame,
    duplicates: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Join everything into one row per commit (columns: FEATURE_COLUMNS).

    flagged      - output of flag_commits() (needs hash, author_email, flag)
    file_changes - file_changes.csv rows
    complexity   - read_complexity() rows as a table
    survival     - read_survival() table
    duplicates   - read_duplicates() table (optional)

    Only code files count towards complexity_delta. Lines that sit inside a
    duplicated function do not count as surviving, and are reported as
    duplicate_lines. 'survival' is surviving lines divided by lines added
    (0.0 when nothing was added, never above 1.0).
    The input tables are not modified.
    """
    added = _sum_by_kind(
        file_changes.assign(kind=file_changes["path"].map(file_kind)), "lines_added"
    ).add_suffix("_lines")
    duplicated = _sum_by_kind(
        pd.DataFrame(columns=["hash", "kind", "duplicate_lines"]) if duplicates is None else duplicates,
        "duplicate_lines",
    )
    kept = (
        _sum_by_kind(survival, "surviving_lines")
        .sub(duplicated, fill_value=0)
        .clip(lower=0)
        .add_prefix("surviving_")
    )

    code_complexity = (
        complexity[complexity["path"].map(file_kind) == "code"]
        .groupby("hash")["complexity_delta"].sum()
    )

    out = (
        flagged[["hash", "author_email", "flag"]]
        .join(added, on="hash")
        .join(code_complexity, on="hash")
        .join(kept, on="hash")
        .join(duplicated.sum(axis=1).rename("duplicate_lines"), on="hash")
    )
    numbers = [*added.columns, "complexity_delta", *kept.columns, "duplicate_lines"]
    out[numbers] = out[numbers].astype(float).fillna(0).astype(int)

    lines_added = out[added.columns].sum(axis=1)
    lines_kept = out[kept.columns].sum(axis=1)
    out["survival"] = (lines_kept / lines_added.where(lines_added > 0)).fillna(0.0).clip(upper=1.0)
    return out


def extract_features(repo_path: str, commits: list[dict] | None = None) -> pd.DataFrame:
    """
    Read a repository and return one row of features per commit, oldest first
    (columns: FEATURE_COLUMNS). A repository with no commits gives an empty table.

    A caller that has already called read_commits(repo_path) can pass the result
    as `commits` to save one pass over the repository.
    """
    if commits is None:
        commits = read_commits(repo_path)
    if not commits:
        return pd.DataFrame(columns=FEATURE_COLUMNS)

    file_changes = pd.DataFrame(read_file_changes(repo_path), columns=FILE_CHANGE_COLUMNS)
    no_ops = frozenset(read_whitespace_only_commits(repo_path)) | frozenset(read_syntax_noop_commits(repo_path))
    flagged = flag_commits(pd.DataFrame(commits), file_changes, no_ops)
    complexity = pd.DataFrame(
        read_complexity(repo_path), columns=["hash", "path", "complexity_delta"]
    )
    duplicates = read_duplicates(repo_path, {c["hash"]: i for i, c in enumerate(commits)}, no_ops)
    return build_features(flagged, file_changes, complexity, read_survival(repo_path, no_ops), duplicates)
