import pandas as pd
import pytest

from fairshare_ml.cleaning.features import (
    FEATURE_COLUMNS,
    build_features,
    extract_features,
    read_duplicates,
)
from fairshare_ml.cleaning.read_commits import read_commits
from fairshare_ml.cleaning.syntax import parse_functions
from fairshare_ml.inference import analyze_repository
from tests.helpers import git, init_repo

ALICE, BOB, CARA, DAN = (f"{n} <{n.lower()}@uni.edu>" for n in ("Alice", "Bob", "Cara", "Dan"))

ORIGINAL = '''def compute(items, limit):
    total = 0
    for item in items:
        if item > limit:
            total += item * 2
        elif item < 0:
            total -= 1
    return total
'''
COPY = '''def calc(values, cap):
    # renamed copy
    acc = 0
    for v in values:
        if v > cap:  acc += v * 2
        elif v < 0:
            acc -= 1
    return acc
'''
DIFFERENT = ORIGINAL.replace("compute", "other").replace("* 2", "* 9")
TINY = "def tiny(x):\n    return x + 1\n"
OUTER = '''def outer(data, limit):
    def inner(items, cap):
        total = 0
        for item in items:
            if item > cap:
                total += item
            elif item < 0:
                total -= 1
        return total
    first = inner(data, limit)
    second = inner(data, limit + 1)
    return first + second
'''
JAVA = '''class A {
    int compute(int[] items, int limit) {
        int total = 0;
        for (int item : items) {
            if (item > limit) { total += item * 2; } else if (item < 0) { total -= 1; }
        }
        return total;
    }
}
'''
JAVA_COPY = JAVA.replace("class A", "class B").replace("compute", "calc").replace("items", "values").replace("limit", "cap").replace("total", "acc").replace("item", "v")
SCRIPT = '''function compute(items, limit) {
  let total = 0;
  for (const item of items) {
    if (item > limit) { total += item * 2; } else if (item < 0) { total -= 1; }
  }
  return total;
}
'''
SCRIPT_COPY = SCRIPT.replace("compute", "calc").replace("items", "values").replace("limit", "cap").replace("total", "acc").replace("item", "v")


def commit(repo, author: str, files: dict) -> None:
    """Write (or, for None, delete) files and commit them as `author`."""
    for name, text in files.items():
        if text is None:
            git(["rm", "-q", name], cwd=str(repo))
            continue
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text, encoding="utf-8", newline="\n")
    git(["add", "-A"], cwd=str(repo))
    git(["commit", f"--author={author}", "-m", "change"], cwd=str(repo))


def duplicates(repo) -> list:
    """(commit number, kind, duplicate lines) for every duplicate found, oldest commit first."""
    order = {c["hash"]: i for i, c in enumerate(read_commits(str(repo)))}
    table = read_duplicates(str(repo), order)
    return sorted((order[row.hash], row.kind, row.duplicate_lines) for row in table.itertuples())


def function_lines(path: str, source: str) -> int:
    """How many lines the first function of a file spans."""
    span = parse_functions(path, source)[0]
    return span.end - span.start + 1


@pytest.fixture
def team_repo(tmp_path):
    """
    c0 Alice  z.py: the original function and a tiny function
    c1 Bob    a.py: a renamed, commented copy of the original (sorts before z.py)
    c2 Cara   m.py: a different function (another literal)
    c3 Bob    b.py: a copy of the tiny function
    """
    repo = init_repo(tmp_path / "team")
    commit(repo, ALICE, {"z.py": ORIGINAL + "\n" + TINY})
    commit(repo, BOB, {"a.py": COPY})
    commit(repo, CARA, {"m.py": DIFFERENT})
    commit(repo, BOB, {"b.py": TINY})
    return repo


class TestReadDuplicates:
    """read_duplicates() finds later copies of functions."""

    def test_the_later_copy_is_the_duplicate_whatever_the_file_name(self, team_repo):
        """Bob's copy (c1) is the duplicate even though 'a.py' sorts before the original 'z.py'."""
        assert duplicates(team_repo) == [(1, "code", len(COPY.splitlines()))]

    def test_different_and_tiny_functions_are_not_duplicates(self, team_repo):
        """Cara's different function and the tiny copy are never reported."""
        assert {commit for commit, _, _ in duplicates(team_repo)} == {1}

    def test_a_copy_inside_one_file_is_found(self, tmp_path):
        """Pasting a function again later in the same file makes the second one a duplicate."""
        repo = init_repo(tmp_path / "same")
        commit(repo, ALICE, {"x.py": ORIGINAL})
        commit(repo, ALICE, {"x.py": ORIGINAL + "\n" + COPY})
        assert duplicates(repo) == [(1, "code", len(COPY.splitlines()))]

    def test_nested_functions_are_counted_once(self, tmp_path):
        """A copied function that contains a big inner function counts its lines once."""
        repo = init_repo(tmp_path / "nested")
        commit(repo, ALICE, {"z.py": OUTER})
        commit(repo, BOB, {"a.py": OUTER.replace("outer", "wrapper")})
        assert duplicates(repo) == [(1, "code", len(OUTER.splitlines()))]

    def test_a_small_edit_defeats_exact_matching(self, tmp_path):
        """Known limit: changing one literal in the copy makes it a different function."""
        repo = init_repo(tmp_path / "edit")
        commit(repo, ALICE, {"z.py": ORIGINAL})
        commit(repo, BOB, {"a.py": COPY})
        commit(repo, DAN, {"a.py": COPY.replace("* 2", "* 3")})
        assert duplicates(repo) == []

    def test_a_copy_deleted_later_does_not_count(self, tmp_path):
        """Only what is still in the final code is reported."""
        repo = init_repo(tmp_path / "deleted")
        commit(repo, ALICE, {"z.py": ORIGINAL})
        commit(repo, BOB, {"a.py": COPY})
        commit(repo, BOB, {"a.py": None})
        assert duplicates(repo) == []

    def test_copies_in_generated_folders_are_ignored(self, tmp_path):
        """A duplicate inside dist/ is generated output, not someone's work."""
        repo = init_repo(tmp_path / "generated")
        commit(repo, ALICE, {"z.py": ORIGINAL})
        commit(repo, BOB, {"dist/a.py": COPY})
        assert duplicates(repo) == []

    @pytest.mark.parametrize("original_path, copy_path, original, copy", [
        ("A.java", "B.java", JAVA, JAVA_COPY),
        ("a.js", "b.js", SCRIPT, SCRIPT_COPY),
        ("a.ts", "b.ts", SCRIPT, SCRIPT_COPY),
    ])
    def test_other_languages(self, tmp_path, original_path, copy_path, original, copy):
        """Java, JavaScript and TypeScript copies are found, counting only the function's own lines."""
        repo = init_repo(tmp_path / "lang")
        commit(repo, ALICE, {original_path: original})
        commit(repo, BOB, {copy_path: copy})
        assert duplicates(repo) == [(1, "code", function_lines(copy_path, copy))]

    def test_empty_repository_and_bad_path(self, tmp_path):
        """An empty repository gives an empty table; a missing folder raises."""
        table = read_duplicates(str(init_repo(tmp_path / "empty")), {})
        assert table.empty and list(table.columns) == ["hash", "kind", "duplicate_lines"]
        with pytest.raises(FileNotFoundError):
            read_duplicates(str(tmp_path / "nope"), {})


class TestInFeaturesAndScores:
    """Duplicates reduce credit, and the copier is flagged."""

    def test_copied_lines_do_not_count_as_surviving(self, team_repo):
        """Bob's copy commit has duplicate lines and no surviving code; the original is untouched."""
        features = extract_features(str(team_repo)).reset_index(drop=True)
        assert list(features.columns) == FEATURE_COLUMNS
        copy = features.loc[1]
        assert (copy["duplicate_lines"], copy["surviving_code"], copy["survival"]) == (len(COPY.splitlines()), 0, 0.0)
        original = features.loc[0]
        assert original["duplicate_lines"] == 0
        assert original["surviving_code"] == len((ORIGINAL + "\n" + TINY).splitlines())

    def test_the_copier_is_flagged_and_earns_nothing_for_the_copy(self, team_repo):
        """Bob gets the duplicated_code flag and only his tiny function earns points."""
        members = [{"member_id": f"m_{i}", "emails": [f"{n}@uni.edu"]} for i, n in enumerate(["alice", "bob", "cara"])]
        response = analyze_repository({"team_id": "t", "repo_path": str(team_repo), "members": members})
        alice, bob, cara = response["members"]
        assert bob["flags"] == ["duplicated_code"]
        assert alice["flags"] == [] and cara["flags"] == []
        assert bob["share"] < 0.15
        assert [e["reason"].split(";")[0] for e in bob["evidence"]] == ["Added 2 code lines (complexity +1)"]


class TestBuildFeaturesWithDuplicates:
    """build_features() subtracts duplicate lines from surviving lines."""

    @staticmethod
    def tables(duplicate_lines: int):
        """One commit with 10 surviving code lines and the given number of duplicate lines."""
        flagged = pd.DataFrame({"hash": ["h"], "author_email": ["a@x"], "flag": ["substantive"]})
        files = pd.DataFrame([("h", "a.py", 10)], columns=["hash", "path", "lines_added"])
        complexity = pd.DataFrame(columns=["hash", "path", "complexity_delta"])
        survival = pd.DataFrame([("h", "code", 10)], columns=["hash", "kind", "surviving_lines"])
        duplicates = pd.DataFrame([("h", "code", duplicate_lines)], columns=["hash", "kind", "duplicate_lines"])
        return flagged, files, complexity, survival, duplicates

    def test_duplicate_lines_are_subtracted(self):
        """4 of 10 surviving lines are duplicates, so 6 count."""
        row = build_features(*self.tables(4)).iloc[0]
        assert (row["surviving_code"], row["duplicate_lines"], row["survival"]) == (6, 4, 0.6)

    def test_surviving_lines_never_go_below_zero(self):
        """More duplicate lines than surviving lines gives 0, not a negative number."""
        row = build_features(*self.tables(25)).iloc[0]
        assert row["surviving_code"] == 0 and row["survival"] == 0.0

    def test_without_a_duplicates_table_nothing_changes(self):
        """The duplicates argument is optional."""
        row = build_features(*self.tables(0)[:4]).iloc[0]
        assert (row["surviving_code"], row["duplicate_lines"], row["survival"]) == (10, 0, 1.0)
