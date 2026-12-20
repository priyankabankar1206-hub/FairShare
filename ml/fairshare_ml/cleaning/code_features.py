"""
Per-file syntax-tree features (section 5.3): edit size, new logic, test and documentation signals.

All of them come from parsing a file before and after a commit with tree-sitter and comparing
the two trees. Comments and whitespace never count as edits.
"""
import hashlib
from collections import Counter

import pandas as pd
from pydriller import Repository

from fairshare_ml.cleaning.features import file_kind
from fairshare_ml.cleaning.read_commits import validate_repo_path
from fairshare_ml.cleaning.syntax import FUNCTION_TYPES, _parser, language_for

LOGIC_TYPES = {
    "branches": {
        "python": {"if_statement", "elif_clause", "case_clause", "conditional_expression"},
        "java": {"if_statement", "switch_block_statement_group", "switch_rule", "ternary_expression"},
        "script": {"if_statement", "switch_case", "ternary_expression"},
    },
    "loops": {
        "python": {"for_statement", "while_statement"},
        "java": {"for_statement", "enhanced_for_statement", "while_statement", "do_statement"},
        "script": {"for_statement", "for_in_statement", "while_statement", "do_statement"},
    },
    "classes": {
        "python": {"class_definition"},
        "java": {"class_declaration", "interface_declaration", "enum_declaration", "record_declaration"},
        "script": {"class_declaration", "class"},
    },
}
CALL_TYPES = {"call", "call_expression", "method_invocation"}
ASSERT_PREFIXES = ("assert", "expect")

ROW_COLUMNS = [
    "hash", "path", "kind", "syntax_added", "syntax_removed",
    "new_functions", "new_branches", "new_loops", "new_classes",
    "new_tests", "new_assertions", "new_comments",
]


def _family(language: str) -> str:
    return language if language in ("python", "java") else "script"


def _callee_name(node) -> str:
    """Last name of the thing being called, lower-case ('self.assertEqual' -> 'assertequal')."""
    target = node.child_by_field_name("function") or node.child_by_field_name("name")
    if target is None:
        return ""
    text = target.text.decode("utf-8", "replace")
    return text.replace("(", ".").split(".")[-1].strip().lower()


def profile(path: str, source) -> tuple[Counter, Counter]:
    """
    (subtree_counter, kind_counter) for one source file.

    subtree_counter counts every named syntax node by a hash of its whole subtree (token text
    included, comments excluded), so comparing two of them shows which nodes were added or
    removed. kind_counter counts functions, branches, loops, classes, assertions and comments.
    Unsupported languages and empty files give two empty counters.
    """
    language = language_for(path)
    if language is None or not source:
        return Counter(), Counter()
    data = source.encode("utf-8") if isinstance(source, str) else source
    family = _family(language)
    function_types = FUNCTION_TYPES[language]
    subtrees, kinds = Counter(), Counter()

    # post-order walk so each node's hash can use its children's hashes
    stack = [(_parser(language).parse(data).root_node, False)]
    hashes: dict = {}
    while stack:
        node, done = stack.pop()
        if not done:
            if "comment" in node.type:
                kinds["comments"] += 1
                continue
            stack.append((node, True))
            stack.extend((child, False) for child in node.children)
            continue
        if node.children:
            parts = [hashes[child.id] for child in node.children if child.id in hashes]
            digest = hashlib.sha1(("(" + node.type + "|" + "|".join(parts)).encode()).hexdigest()
        else:
            digest = hashlib.sha1((node.type + ":" + node.text.decode("utf-8", "replace")).encode()).hexdigest()
        hashes[node.id] = digest
        if node.is_named:
            subtrees[digest] += 1
            if node.type in function_types:
                kinds["functions"] += 1
            for name, by_family in LOGIC_TYPES.items():
                if node.type in by_family[family]:
                    kinds[name] += 1
            if node.type == "assert_statement" or (
                node.type in CALL_TYPES and _callee_name(node).startswith(ASSERT_PREFIXES)
            ):
                kinds["assertions"] += 1
    return subtrees, kinds


def file_row(path: str, before, after) -> dict:
    """The feature row of one changed file (keys: ROW_COLUMNS without hash)."""
    sub_before, kinds_before = profile(path, before)
    sub_after, kinds_after = profile(path, after)
    grown = lambda key: max(kinds_after[key] - kinds_before[key], 0)
    return {
        "path": path,
        "kind": file_kind(path),
        "syntax_added": sum((sub_after - sub_before).values()),
        "syntax_removed": sum((sub_before - sub_after).values()),
        "new_functions": grown("functions"),
        "new_branches": grown("branches"),
        "new_loops": grown("loops"),
        "new_classes": grown("classes"),
        "new_tests": grown("functions") if file_kind(path) == "test" else 0,
        "new_assertions": grown("assertions"),
        "new_comments": grown("comments"),
    }


def _source(changed, attribute: str):
    """A changed file's text, or None when git cannot supply it (a submodule, a missing object)."""
    try:
        return getattr(changed, attribute)
    except Exception:
        return None


def read_code_features(repo_path: str) -> pd.DataFrame:
    """One row per changed file per commit (columns: ROW_COLUMNS). Merge commits give no rows."""
    validate_repo_path(repo_path)
    rows = []
    for commit in Repository(repo_path).traverse_commits():
        for changed in commit.modified_files:
            path = (changed.new_path or changed.old_path).replace("\\", "/")
            rows.append({"hash": commit.hash, **file_row(path, _source(changed, "source_code_before"), _source(changed, "source_code"))})
    return pd.DataFrame(rows, columns=ROW_COLUMNS)


COMMIT_COLUMNS = [
    "tree_edit_size", "new_functions", "new_branches", "new_loops", "new_classes",
    "new_test_functions", "new_assertions", "new_comments",
]


def commit_code_features(rows: pd.DataFrame) -> pd.DataFrame:
    """
    Sum file rows into one row per commit (index = hash, columns: COMMIT_COLUMNS).

    tree_edit_size = nodes added + removed, code files only. new_functions/branches/loops/classes:
    code files only. new_test_functions and new_assertions: test files only. new_comments: code
    files. Generated files are ignored. A tree edit counts every ancestor node whose subtree
    changed, so one edited line costs a few nodes: compare sizes, do not read it as 'lines'.
    """
    empty = pd.DataFrame(columns=COMMIT_COLUMNS, dtype=int)
    rows = rows[rows["kind"] != "generated"]
    if rows.empty:
        return empty
    code, test = rows[rows["kind"] == "code"], rows[rows["kind"] == "test"]
    out = pd.DataFrame(index=pd.Index(rows["hash"].unique(), name="hash"))
    out["tree_edit_size"] = (code["syntax_added"] + code["syntax_removed"]).groupby(code["hash"]).sum()
    for column in ("new_functions", "new_branches", "new_loops", "new_classes", "new_comments"):
        out[column] = code[column].groupby(code["hash"]).sum()
    out["new_test_functions"] = test["new_tests"].groupby(test["hash"]).sum()
    out["new_assertions"] = test["new_assertions"].groupby(test["hash"]).sum()
    return out.fillna(0).astype(int)[COMMIT_COLUMNS]
