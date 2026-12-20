import pandas as pd
import pytest

from fairshare_ml.cleaning.code_features import ROW_COLUMNS, commit_code_features, file_row, profile, read_code_features
from fairshare_ml.cleaning.extended import EXTENDED_COLUMNS, extract_extended_features
from fairshare_ml.cleaning.reach import commit_reach, import_graph, reach_by_file
from tests.helpers import git, init_repo

PY = (
    "def total(items, limit):\n"
    "    result = 0\n"
    "    for item in items:\n"
    "        if item > limit:\n"
    "            result += item\n"
    "        elif item == limit:\n"
    "            result -= 1\n"
    "    return result\n"
)


def commit(repo, files: dict, message="c", author="Alice <alice@uni.edu>"):
    for path, text in files.items():
        target = repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")
    git(["add", "-A"], cwd=str(repo))
    git(["commit", "-q", "-m", message, "--author", author], cwd=str(repo))


class TestFileRow:
    def test_new_file_counts_logic(self):
        row = file_row("src/a.py", None, PY)
        assert (row["new_functions"], row["new_loops"], row["new_branches"]) == (1, 1, 2)
        assert row["syntax_added"] > 20 and row["syntax_removed"] == 0

    @pytest.mark.parametrize("after", [
        PY.replace("    result = 0\n", "    # start at zero\n    result = 0\n"),
        PY.replace("result = 0", "result  =  0").replace("\n    return", "\n\n    return"),
    ])
    def test_comments_and_whitespace_are_not_edits(self, after):
        row = file_row("src/a.py", PY, after)
        assert row["syntax_added"] == 0 and row["syntax_removed"] == 0

    def test_real_change_is_an_edit_and_small_vs_new_function(self):
        small = file_row("src/a.py", PY, PY.replace("item > limit", "item >= limit"))
        big = file_row("src/a.py", PY, PY + "\n" + PY.replace("total", "other"))
        assert 0 < small["syntax_added"] < big["syntax_added"]

    def test_deleting_code_gives_removed_not_new(self):
        row = file_row("src/a.py", PY, "")
        assert row["syntax_removed"] > 0 and row["new_functions"] == 0 and row["syntax_added"] == 0

    def test_test_file_signals(self):
        source = "def test_a():\n    assert f(1) == 2\n\ndef test_b(self):\n    self.assertEqual(f(2), 3)\n"
        row = file_row("tests/test_a.py", None, source)
        assert row["new_tests"] == 2 and row["new_assertions"] == 2

    def test_javascript_and_java(self):
        js = file_row("web/a.ts", None, "export function f(x: number) { if (x) { return 1 } while (x) { x-- } return 2 }\n"
                                         "describe('a', () => { it('b', () => { expect(f(1)).toBe(1) }) })\n")
        assert js["new_functions"] >= 1 and js["new_loops"] == 1 and js["new_branches"] == 1 and js["new_assertions"] == 1
        java = file_row("src/A.java", None, "class A { int f(int x) { for (int i=0;i<x;i++) { if (i>1) { x--; } } return x; } }")
        assert (java["new_classes"], java["new_functions"], java["new_loops"], java["new_branches"]) == (1, 1, 1, 1)

    def test_unsupported_and_broken_input(self):
        assert profile("notes.txt", "hello") == (profile("x.rb", "y")[0], profile("x.rb", "y")[1])
        assert file_row("README.md", None, "# hi")["syntax_added"] == 0
        file_row("src/a.py", None, "def broken(:\n")  # must not raise


class TestCommitFeatures:
    def rows(self, *specs):
        return pd.DataFrame([{"hash": h, "path": p, "kind": k, "syntax_added": a, "syntax_removed": r,
                              "new_functions": f, "new_branches": 0, "new_loops": 0, "new_classes": 0,
                              "new_tests": t, "new_assertions": s, "new_comments": 0}
                             for h, p, k, a, r, f, t, s in specs], columns=ROW_COLUMNS)

    def test_code_and_test_files_are_kept_apart_and_generated_ignored(self):
        out = commit_code_features(self.rows(
            ("h1", "src/a.py", "code", 10, 2, 1, 0, 0),
            ("h1", "tests/test_a.py", "test", 30, 0, 1, 1, 4),
            ("h1", "package-lock.json", "generated", 999, 0, 0, 0, 0),
        ))
        row = out.loc["h1"]
        assert (row["tree_edit_size"], row["new_functions"], row["new_test_functions"], row["new_assertions"]) == (12, 1, 1, 4)

    def test_empty_input(self):
        assert commit_code_features(self.rows()).empty


class TestReach:
    def build(self, tmp_path):
        repo = init_repo(tmp_path / "r")
        commit(repo, {
            "pkg/core.py": PY,
            "pkg/util.py": "from pkg.core import total\nimport os\n",
            "pkg/sub/deep.py": "from ..core import total\nfrom . import helper\n",
            "pkg/sub/helper.py": "X = 1\n",
            "app.py": "import pkg.core\nimport json\n",
            "web/a.ts": "import { b } from './b'\nconst c = require('../web/c')\nimport x from 'react'\n",
            "web/b.ts": "export const b = 1\n",
            "web/c.js": "module.exports = 1\n",
            "java/com/acme/Foo.java": "package com.acme;\nimport com.acme.util.Bar;\nimport java.util.List;\nclass Foo {}\n",
            "java/com/acme/util/Bar.java": "package com.acme.util;\nclass Bar {}\n",
        })
        return str(repo)

    def test_import_graph(self, tmp_path):
        g = import_graph(self.build(tmp_path))
        assert g["pkg/util.py"] == {"pkg/core.py"}
        assert g["app.py"] == {"pkg/core.py"}
        assert g["pkg/sub/deep.py"] == {"pkg/core.py", "pkg/sub/helper.py"}
        assert g["web/a.ts"] == {"web/b.ts", "web/c.js"}
        assert g["java/com/acme/Foo.java"] == {"java/com/acme/util/Bar.java"}

    def test_reach_counts_distinct_importers(self, tmp_path):
        reach = reach_by_file(import_graph(self.build(tmp_path)))
        assert reach["pkg/core.py"] == 3 and reach["web/b.ts"] == 1 and reach["app.py"] == 0

    def test_commit_reach_sums_changed_files(self):
        changes = pd.DataFrame({"hash": ["h1", "h1", "h2", "h2"], "path": ["a.py", "b.py", "b.py", "gone.py"]})
        out = commit_reach(changes, {"a.py": 2, "b.py": 3})
        assert out["h1"] == 5 and out["h2"] == 3


def test_extended_features_end_to_end(tmp_path):
    repo = init_repo(tmp_path / "r")
    commit(repo, {"src/core.py": PY}, "add core")
    commit(repo, {"src/app.py": "from src.core import total\n" + PY.replace("total", "run"),
                  "tests/test_core.py": "from src.core import total\n\ndef test_t():\n    assert total([1], 0) == 1\n"}, "app+test")
    commit(repo, {"src/core.py": PY.replace("    result = 0\n", "    # init\n    result = 0\n")}, "comment only")
    df = extract_extended_features(str(repo))
    assert list(df.columns) == EXTENDED_COLUMNS and len(df) == 3
    first, second, third = (df.iloc[i] for i in range(3))
    assert first["new_functions"] == 1 and first["reach"] == 2  # core.py imported by app.py and the test
    assert second["new_test_functions"] == 1 and second["new_assertions"] == 1
    assert third["tree_edit_size"] == 0 and third["new_comments"] == 1


def test_empty_repository_gives_empty_table(tmp_path):
    repo = init_repo(tmp_path / "r")
    assert extract_extended_features(str(repo)).empty


def test_a_submodule_in_the_history_does_not_crash(tmp_path):
    """Real repositories have git submodules: their content cannot be read and must count as empty."""
    repo = init_repo(tmp_path / "r")
    commit(repo, {"src/core.py": PY}, "add core")
    git(["update-index", "--add", "--cacheinfo", "160000,0269f3d188eaff07c44a800f35f7351f9e0aefb0,docs/_themes"], cwd=str(repo))
    git(["commit", "-q", "-m", "add submodule", "--author", "Alice <alice@uni.edu>"], cwd=str(repo))
    rows = read_code_features(str(repo))
    sub = rows[rows["path"] == "docs/_themes"].iloc[0]
    assert sub["syntax_added"] == 0 and sub["new_functions"] == 0
    assert len(extract_extended_features(str(repo))) == 2
