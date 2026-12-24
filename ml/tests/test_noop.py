from pathlib import Path

import pytest

from fairshare_ml.benchmark.gaming import Record, apply_transform, load_history, write_history
from fairshare_ml.benchmark.reposim import members_for, simulate, write_repo
from fairshare_ml.cleaning.features import _blame_lines, extract_features
from fairshare_ml.cleaning.noop import file_fingerprint, ignore_revs_file, read_syntax_noop_commits
from fairshare_ml.cleaning.read_commits import read_commits
from fairshare_ml.inference import analyze_repository

T0 = 1_700_000_000
PY = '''import os

def total(items, limit):
    """Sum big items."""
    result = 0
    for item in items:
        if item > limit:
            result += item
    return helper(result, os.sep)

def other(a, b):
    return helper(a, b)
'''


def fp(source, path="a.py"):
    return file_fingerprint(path, source)


class TestFingerprint:
    @pytest.mark.parametrize("changed", [
        PY.replace("    result = 0\n", "    # start\n    result = 0\n"),                                   # comment
        PY.replace("result = 0", "result  =  0").replace("\n\n\n", "\n"),                                  # whitespace
        PY.replace('"""Sum big items."""', '"""Add up the big items."""'),                                  # docstring in a block
        PY.replace("result", "acc"),                                                                       # local rename
        PY.replace("items", "xs").replace("item", "x").replace("limit", "cap"),                           # more local renames
        PY.replace("def total(items, limit)", "def total(a1, b1)").replace("items", "a1").replace("limit", "b1"),
        PY.replace("helper", "assist"),                                                                    # global renamed everywhere
    ])
    def test_these_changes_leave_the_fingerprint_alone(self, changed):
        assert changed != PY and fp(changed) == fp(PY)

    def test_locals_may_be_renamed_differently_in_each_function(self):
        one = "def f(x):\n    y = x + 1\n    return y\n\ndef g(x):\n    y = x * 2\n    return y\n"
        other = "def f(a):\n    b = a + 1\n    return b\n\ndef g(c):\n    d = c * 2\n    return d\n"
        assert fp(one) == fp(other)

    @pytest.mark.parametrize("changed", [
        PY.replace("item > limit", "item >= limit"),                       # logic
        PY.replace("result += item", "result -= item"),
        PY.replace("return helper(result, os.sep)", "return other(result, os.sep)"),        # a different function is called
        PY.replace("helper(a, b)", "assist(a, b)"),                        # only one call site renamed
        PY.replace("result = 0", "result = 1"),                            # a literal
        PY.replace("for item in items:", "while items:"),
        PY.replace("    return helper(a, b)", "    return helper(a, b) + 1"),
    ])
    def test_real_changes_do_change_it(self, changed):
        assert fp(changed) != fp(PY)

    def test_two_locals_merged_into_one_is_not_a_rename(self):
        assert fp("def f(a, b):\n    return a + b\n") != fp("def f(a, b):\n    return a + a\n")

    def test_attribute_and_keyword_names_are_not_locals(self):
        base = "def f(total):\n    return g(total=total).total\n"
        assert fp(base.replace("(total)", "(amount)").replace("=total", "=amount")) == fp(base)       # the parameter only
        assert fp(base.replace(".total", ".amount")) != fp(base)                                      # the attribute is real API

    def test_unusable_input(self):
        assert fp("def broken(:\n") is None and fp("") is None and fp(None) is None and file_fingerprint("notes.txt", "x") is None

    def test_javascript_and_java_use_the_file_wide_rule(self):
        import re
        js = "function f(a, b) { const c = a + b; return c; }\n"
        assert fp(re.sub(r"\bc\b", "total", js), "a.js") == fp(js, "a.js") and fp(js.replace("+", "-"), "a.js") != fp(js, "a.js")
        java = "class A { int f(int a) { int b = a + 1; return b; } }\n"
        assert fp(re.sub(r"\bb\b", "r", java), "A.java") == fp(java, "A.java") and fp(java.replace("1", "2"), "A.java") != fp(java, "A.java")


def history(tmp_path, records):
    return str(write_history(records, tmp_path / "r"))


class TestNoopCommits:
    def test_which_commits_are_no_ops(self, tmp_path):
        records = [
            Record("A", "a@x.y", T0, "write", {"src/a.py": PY.encode(), "README.md": b"# hi\n"}),
            Record("B", "b@x.y", T0 + 1, "comment", {"src/a.py": PY.replace("    result = 0\n", "    # start\n    result = 0\n").encode()}),
            Record("B", "b@x.y", T0 + 2, "rename", {"src/a.py": PY.replace("result", "acc").encode()}),
            Record("B", "b@x.y", T0 + 3, "rename and docs", {"src/a.py": PY.replace("result", "acc2").encode(), "README.md": b"# hello\n"}),
            Record("B", "b@x.y", T0 + 4, "real change", {"src/a.py": PY.replace("item > limit", "item >= limit").encode()}),
            Record("B", "b@x.y", T0 + 5, "new file", {"src/b.py": b"x = 1\n"}),
            Record("B", "b@x.y", T0 + 6, "generated only", {"package-lock.json": b"{}\n" * 20}),
            Record("B", "b@x.y", T0 + 7, "delete", {"src/b.py": None}),
            Record("B", "b@x.y", T0 + 8, "text file only", {"notes.txt": b"hi\n"}),
        ]
        repo = history(tmp_path, records)
        noops = read_syntax_noop_commits(repo)
        hashes = [c["hash"] for c in read_commits(repo)]
        assert [h in noops for h in hashes] == [False, True, True, False, False, False, False, False, False]

    def test_flags_in_the_feature_table(self, tmp_path):
        records = [Record("A", "a@x.y", T0, "write", {"src/a.py": PY.encode()}),
                   Record("B", "b@x.y", T0 + 1, "rename", {"src/a.py": PY.replace("result", "acc").encode()})]
        table = extract_features(history(tmp_path, records))
        assert table["flag"].tolist() == ["substantive", "no_op"]


class TestBlameLooksThroughNoOps:
    def test_renamed_lines_stay_with_their_author(self, tmp_path):
        records = [Record("A", "a@x.y", T0, "write", {"src/a.py": PY.encode()}),
                   Record("B", "b@x.y", T0 + 1, "rename", {"src/a.py": PY.replace("result", "acc").encode()})]
        repo = history(tmp_path, records)
        first, second = [c["hash"] for c in read_commits(repo)]
        assert {sha for sha, _ in _blame_lines(repo, "src/a.py")} == {first, second}               # without: the renamer owns those lines
        with ignore_revs_file({second}) as ignore:
            assert {sha for sha, _ in _blame_lines(repo, "src/a.py", ignore)} == {first}              # with: the writer keeps them
        table = extract_features(repo).set_index("hash")
        assert table.loc[first, "surviving_code"] == table.loc[first, "code_lines"] and table.loc[second, "surviving_code"] == 0

    def test_the_ignore_file_is_temporary(self):
        with ignore_revs_file(set()) as nothing:
            assert nothing is None
        with ignore_revs_file({"b" * 40, "a" * 40}) as path:
            assert Path(path).read_text().split() == ["a" * 40, "b" * 40]
        assert not Path(path).exists()


@pytest.fixture(scope="module")
def team(tmp_path_factory):
    sim = simulate(["steady", "heavy_lifter", "gamer", "reviewer"], 7)
    repo = str(write_repo(sim, tmp_path_factory.mktemp("noop") / "repo"))
    request = {"team_id": "t", "repo_path": repo, "members": members_for(sim)}
    return request, analyze_repository(request)["members"][2]["share"]


class TestLiteIsNotFooled:
    @pytest.mark.parametrize("name", ["T3", "T4"])
    def test_comment_padding_and_rename_churn_change_nothing(self, team, name, tmp_path):
        request, base = team
        gamed = apply_transform(request["repo_path"], tmp_path / name, name, "person2@sim.test")
        share = analyze_repository({**request, "repo_path": str(gamed)})["members"][2]["share"]
        assert abs(share - base) < 0.01

    def test_the_other_authors_keep_their_surviving_code_after_rename_churn(self, team, tmp_path):
        request, _ = team
        gamed = str(apply_transform(request["repo_path"], tmp_path / "T4", "T4", "person2@sim.test"))
        counted = lambda repo: (lambda f: f[f["flag"] == "substantive"])(extract_features(repo)).groupby("author_email")["surviving_code"].sum()
        before, after = counted(request["repo_path"]), counted(gamed)          # only substantive commits are scored
        for author in before.index:   # git cannot always match a short renamed line back to its writer: allow 15% (it was ~100%)
            assert after[author] == pytest.approx(before[author], abs=max(3, 0.15 * before[author]))


def reference_noop_commits(repo):
    """The slow, simple way (PyDriller diffs): what read_syntax_noop_commits must agree with."""
    from pydriller import Repository
    from pydriller.domain.commit import ModificationType

    from fairshare_ml.cleaning.hygiene import is_generated_path
    from fairshare_ml.cleaning.syntax import language_for

    def source(changed, attribute):
        try:
            return getattr(changed, attribute)
        except Exception:
            return None

    found = set()
    for commit in Repository(repo).traverse_commits():
        files = [(f, (f.new_path or f.old_path).replace("\\", "/")) for f in commit.modified_files]
        files = [(f, p) for f, p in files if not is_generated_path(p)]
        if not files:
            continue
        for f, p in files:
            if f.change_type != ModificationType.MODIFY or language_for(p) is None:
                break
            before, after = file_fingerprint(p, source(f, "source_code_before")), file_fingerprint(p, source(f, "source_code"))
            if before is None or before != after:
                break
        else:
            found.add(commit.hash)
    return found


def test_the_fast_pass_agrees_with_the_simple_one(tmp_path):
    from tests.helpers import git
    sim = simulate(["steady", "heavy_lifter", "gamer", "reviewer"], 7, weeks=5)
    repo = str(write_repo(sim, tmp_path / "sim"))
    gamed = str(apply_transform(repo, tmp_path / "gamed", "T4", "person2@sim.test"))
    mixed = history(tmp_path, [
        Record("A", "a@x.y", T0, "write", {"src/a.py": PY.encode(), "lib/B.java": b"class B { int f(int a) { int b = a; return b; } }\n", "web/c.js": b"function f(a) { return a; }\n"}),
        Record("B", "b@x.y", T0 + 1, "java rename", {"lib/B.java": b"class B { int f(int a) { int r = a; return r; } }\n"}),
        Record("B", "b@x.y", T0 + 2, "js comment", {"web/c.js": b"function f(a) { /* x */ return a; }\n"}),
        Record("B", "b@x.y", T0 + 3, "mixed", {"web/c.js": b"function f(q) { return q; }\n", "src/a.py": PY.replace("result", "acc").encode()}),
        Record("B", "b@x.y", T0 + 4, "binary and code", {"src/a.py": PY.replace("result", "acc").replace("acc", "zz").encode(), "logo.png": b"\x89PNG\x00\xff"}),
        Record("B", "b@x.y", T0 + 5, "broken syntax", {"src/a.py": b"def broken(:\n"}),
        Record("B", "b@x.y", T0 + 6, "back to good", {"src/a.py": PY.encode()}),
    ])
    for path in (repo, gamed, mixed):
        assert read_syntax_noop_commits(path) == reference_noop_commits(path), path


def test_a_submodule_and_a_repository_without_commits_are_handled(tmp_path):
    from tests.helpers import git, init_repo
    assert read_syntax_noop_commits(str(init_repo(tmp_path / "empty"))) == set()
    repo = init_repo(tmp_path / "sub")
    (repo / "a.py").write_text(PY, newline="\n")
    git(["add", "-A"], cwd=str(repo))
    git(["commit", "-q", "-m", "one", "--author", "A <a@x.y>"], cwd=str(repo))
    git(["update-index", "--add", "--cacheinfo", "160000,0269f3d188eaff07c44a800f35f7351f9e0aefb0,docs/theme"], cwd=str(repo))
    git(["commit", "-q", "-m", "submodule", "--author", "A <a@x.y>"], cwd=str(repo))
    assert read_syntax_noop_commits(str(repo)) == set() == reference_noop_commits(str(repo))
