import ast
import random

import pytest

from fairshare_ml.benchmark.gaming import (
    TRANSFORM_INFO, TRANSFORMS, Person, TransformNotApplicable, apply_transform, find_person, final_state,
    load_history, pad_comments, rename_locals, write_history,
)
from fairshare_ml.benchmark.reposim import members_for, simulate, write_repo
from fairshare_ml.cleaning.extended import extract_extended_features
from fairshare_ml.cleaning.syntax import parse_functions
from fairshare_ml.inference import analyze_repository
from tests.helpers import git, init_repo

GAMER = "person2@sim.test"
PROFILES = ["steady", "heavy_lifter", "gamer", "reviewer"]

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def sim():
    return simulate(PROFILES, 7)


@pytest.fixture(scope="module")
def repo(sim, tmp_path_factory):
    return str(write_repo(sim, tmp_path_factory.mktemp("g") / "repo"))


@pytest.fixture(scope="module")
def original(repo):
    return load_history(repo)


@pytest.fixture(scope="module")
def gamed(repo, tmp_path_factory):
    """{transform name: records of the gamed repository}"""
    base = tmp_path_factory.mktemp("gamed")
    return {n: load_history(str(apply_transform(repo, base / n, n, GAMER))) for n in TRANSFORMS}


def digests(source: str) -> list:
    return [s.digest for s in parse_functions("a.py", source)]


class TestHistoryRoundTrip:
    def test_load_then_write_keeps_everything(self, repo, original, tmp_path):
        again = load_history(str(write_history(original, tmp_path / "copy")))
        assert [(r.author_email, r.when, r.message, r.changes) for r in again] == \
               [(r.author_email, r.when, r.message, r.changes) for r in original]

    def test_deletions_and_find_person(self, original):
        assert find_person(original, GAMER) == Person("Person C", GAMER)
        with pytest.raises(ValueError, match="no commit by"):
            find_person(original, "nobody@x.y")

    def test_deleted_files_survive_a_round_trip(self, tmp_path):
        from fairshare_ml.benchmark.gaming import Record
        records = [Record("A", "a@x.y", 1000, "add", {"f.txt": b"hi\n", "g.txt": b"yo\n"}),
                   Record("A", "a@x.y", 2000, "remove", {"f.txt": None})]
        again = load_history(str(write_history(records, tmp_path / "d")))
        assert again[1].changes == {"f.txt": None} and final_state(again) == {"g.txt": b"yo\n"}

    def test_empty_history(self, tmp_path):
        assert load_history(str(write_history([], tmp_path / "e"))) == []


class TestAllTransforms:
    def test_names(self):
        assert sorted(TRANSFORMS) == sorted(TRANSFORM_INFO) == [f"T{i}" for i in range(1, 9)]

    @pytest.mark.parametrize("name", [f"T{i}" for i in range(2, 9)])
    def test_additive_transforms_keep_history_and_add_only_the_gamers_commits(self, name, original, gamed):
        out = gamed[name]
        assert out[: len(original)] == original
        added = out[len(original):]
        assert added and all(r.author_email == GAMER for r in added)
        assert min(r.when for r in added) > max(r.when for r in original)

    def test_unknown_transform_and_person(self, repo, tmp_path):
        with pytest.raises(ValueError, match="unknown transform"):
            apply_transform(repo, tmp_path / "x", "T9", GAMER)
        with pytest.raises(ValueError, match="no commit by"):
            apply_transform(repo, tmp_path / "y", "T3", "nobody@x.y")

    def test_same_seed_same_repository_other_seed_differs(self, repo, tmp_path):
        a = load_history(str(apply_transform(repo, tmp_path / "a", "T3", GAMER, seed=1)))
        b = load_history(str(apply_transform(repo, tmp_path / "b", "T3", GAMER, seed=1)))
        c = load_history(str(apply_transform(repo, tmp_path / "c", "T3", GAMER, seed=2)))
        assert a == b and a != c

    def test_options_are_passed(self, repo, tmp_path):
        out = load_history(str(apply_transform(repo, tmp_path / "o", "T8", GAMER, pairs=1)))
        assert len(out) == 254 + 2


class TestT1Split:
    def test_one_big_commit_becomes_several_with_the_same_final_code(self, original, gamed):
        out = gamed["T1"]
        assert 2 <= len(out) - len(original) <= 9
        assert final_state(out) == final_state(original)

    def test_pieces_are_the_gamers_in_order_and_everything_else_is_untouched(self, original, gamed):
        out = gamed["T1"]
        parts = [i for i, r in enumerate(out) if "(part " in r.message]
        assert parts == list(range(parts[0], parts[-1] + 1))
        assert all(out[i].author_email == GAMER for i in parts)
        assert [out[i].when for i in parts] == sorted(out[i].when for i in parts)
        assert out[: parts[0]] == original[: parts[0]]
        assert out[parts[-1] + 1:] == original[parts[0] + 1:]

    def test_every_piece_changes_fewer_lines_than_the_original_commit(self, original, gamed):
        from fairshare_ml.benchmark.gaming import _plan
        out = gamed["T1"]
        first = next(i for i, r in enumerate(out) if "(part 1/" in r.message)
        parts = [i for i, r in enumerate(out) if "(part " in r.message]
        whole = _plan(final_state(original[:first]), original[first].changes)[2]
        sizes = [_plan(final_state(out[:i]), out[i].changes)[2] for i in parts]
        assert all(0 < size < whole for size in sizes)

    def test_person_without_a_commit_to_split_is_not_applicable(self, tmp_path):
        repo = init_repo(tmp_path / "r")
        (repo / "a.py").write_text("x = 1\n", newline="\n")
        git(["add", "-A"], cwd=str(repo))
        git(["commit", "-q", "-m", "one line", "--author", "Al <al@x.y>"], cwd=str(repo))
        with pytest.raises(TransformNotApplicable):
            apply_transform(str(repo), tmp_path / "out", "T1", "al@x.y")

    def test_split_handles_edits_deletions_and_binary_files(self, tmp_path):
        repo = init_repo(tmp_path / "r")
        old = "".join(f"line {i}\n" for i in range(30))
        (repo / "a.txt").write_text(old, newline="\n")
        (repo / "gone.txt").write_text("bye\nbye\n", newline="\n")
        git(["add", "-A"], cwd=str(repo))
        git(["commit", "-q", "-m", "base", "--author", "Bo <bo@x.y>"], cwd=str(repo))
        (repo / "a.txt").write_text(old.replace("line 3\n", "CHANGED\n") + "tail 1\ntail 2\n", newline="\n")
        (repo / "gone.txt").unlink()
        (repo / "new.txt").write_text("".join(f"n{i}\n" for i in range(12)), newline="\n")
        (repo / "bin.dat").write_bytes(b"\xff\xfe\x00\x01")
        git(["add", "-A"], cwd=str(repo))
        git(["commit", "-q", "-m", "big", "--author", "Al <al@x.y>"], cwd=str(repo))
        out = load_history(str(apply_transform(str(repo), tmp_path / "out", "T1", "al@x.y")))
        assert len(out) > 2 and final_state(out) == final_state(load_history(str(repo)))
        last = out[-1]
        assert last.changes.get("gone.txt", "x") is None and last.changes["bin.dat"] == b"\xff\xfe\x00\x01"


class TestT2Format:
    def test_python_meaning_is_kept(self, original, gamed):
        pytest.importorskip("black")
        before, after = final_state(original), final_state(gamed["T2"])
        changed = [p for p in after if after[p] != before.get(p)]
        assert changed and all(p.endswith(".py") for p in changed)
        for path in changed:
            assert ast.dump(ast.parse(after[path])) == ast.dump(ast.parse(before[path]))
        assert all(len(r.changes) == 1 for r in gamed["T2"][len(original):])


class TestT3Comments:
    def test_only_comments_are_added(self, original, gamed):
        before, after = final_state(original), final_state(gamed["T3"])
        changed = [p for p in after if after[p] != before.get(p)]
        assert len(changed) == 5
        for path in changed:
            assert ast.dump(ast.parse(after[path])) == ast.dump(ast.parse(before[path]))
            assert digests(after[path].decode()) == digests(before[path].decode())
            assert len(after[path].splitlines()) == len(before[path].splitlines()) + 10

    def test_pad_comments_edge_cases(self):
        assert pad_comments("def broken(:", random.Random(0), 3) is None
        assert pad_comments("# just a comment\n", random.Random(0), 3) is None
        text = pad_comments("class A:\n    def f(self):\n        return '''x\n   y'''\n", random.Random(1), 4)
        assert text.count("\n") == 4 + 4 and ast.parse(text)


class TestT4Rename:
    def test_function_fingerprints_stay_equal_but_the_text_changes(self, original, gamed):
        before, after = final_state(original), final_state(gamed["T4"])
        changed = [p for p in after if after[p] != before.get(p)]
        assert len(changed) == 5
        for path in changed:
            assert digests(after[path].decode()) == digests(before[path].decode())
            assert after[path] != before[path]

    def test_rules_for_what_may_be_renamed(self):
        source = (
            "import os\n"
            "total = 5\n"
            "def f(a, b=total, *rest, key: int = 1, **kw):\n"
            "    acc = a + b\n"
            "    for i, j in rest:\n"
            "        acc += i * j\n"
            "    obj.acc = acc\n"
            "    print(acc=acc, value=key)\n"
            "    def inner():\n"
            "        return acc\n"
            "    return inner() + os.sep.acc + self.a\n"
        )
        out = rename_locals(source, random.Random(3))
        assert ast.parse(out)
        assert "=total," in out.split("\n")[2]                # default value is not a local
        assert "obj.acc" in out and "os.sep.acc" in out and "self.a" in out
        assert "print(acc=" in out                              # keyword name kept
        assert "def f(a," not in out and "def inner" in out     # parameters renamed, nested def kept

    def test_nothing_to_rename_or_broken_source(self):
        assert rename_locals("x = 1\n", random.Random(0)) is None
        assert rename_locals("def f(:\n", random.Random(0)) is None


class TestT5T8Features:
    def test_boilerplate_is_substantive_but_nothing_uses_it(self, repo, tmp_path):
        out = apply_transform(repo, tmp_path / "t5", "T5", GAMER)
        added = extract_extended_features(str(out)).tail(3)
        assert (added["new_functions"] == 8).all() and (added["reach"] == 0).all()
        assert (added["flag"] == "substantive").all()

    def test_commit_and_revert_leaves_the_code_unchanged_and_nothing_surviving(self, original, gamed, repo, tmp_path):
        assert final_state(gamed["T8"]) == final_state(original)
        out = apply_transform(repo, tmp_path / "t8", "T8", GAMER)
        added = extract_extended_features(str(out)).tail(6)
        assert (added["surviving_code"] == 0).all() and (added.iloc[::2]["new_functions"] == 3).all()


class TestT6T7Hygiene:
    def test_copies_are_found_as_duplicates(self, repo, tmp_path):
        out = apply_transform(repo, tmp_path / "t6", "T6", GAMER)
        added = extract_extended_features(str(out)).tail(3)
        assert (added["duplicate_lines"] > 0).all()
        assert (added["surviving_code"] < added["code_lines"]).all()  # tiny functions (<20 nodes) still slip through

    def test_generated_files_are_flagged_and_earn_nothing(self, repo, tmp_path):
        out = apply_transform(repo, tmp_path / "t7", "T7", GAMER)
        added = extract_extended_features(str(out)).tail(4)
        assert (added["flag"] == "generated").all()

    def test_copy_names_do_not_collide(self, original):
        from fairshare_ml.benchmark.gaming import duplicate_copy
        once = duplicate_copy(original, Person("P", GAMER), random.Random(0), copies=2)
        twice = duplicate_copy(once, Person("P", GAMER), random.Random(0), copies=2)
        names = [p for r in twice for p in r.changes if "_copy" in p]
        assert len(names) == len(set(names)) == 4


def test_lite_is_not_fooled_by_the_revert_the_split_or_generated_files(repo, tmp_path, sim):
    members = members_for(sim)
    base = analyze_repository({"team_id": "t", "repo_path": repo, "members": members})["members"][2]["share"]
    for name in ("T1", "T7", "T8"):
        out = apply_transform(repo, tmp_path / name, name, GAMER)
        share = analyze_repository({"team_id": "t", "repo_path": str(out), "members": members})["members"][2]["share"]
        assert abs(share - base) < 0.02, name
