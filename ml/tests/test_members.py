import pytest

from fairshare_ml.benchmark.gaming import Record, write_history
from fairshare_ml.corpus.members import members_from_history
from fairshare_ml.inference import _check_request

T0 = 1_700_000_000


def repo(tmp_path, people):
    """people: [(name, email, commits)] -> path of a repository with those commits."""
    records, i = [], 0
    for name, email, n in people:
        for _ in range(n):
            records.append(Record(name, email, T0 + i * 3600, "c", {f"f{i}.py": b"x\n"}))
            i += 1
    return str(write_history(records, tmp_path / "r"))


def valid(members, path):
    _check_request({"team_id": "t", "repo_path": path, "members": members})


def test_merges_by_name_and_by_email_and_drops_bots(tmp_path):
    path = repo(tmp_path, [("Ann Lee", "ann@home.org", 5), ("Ann Lee", "ann@work.org", 3), ("A. Lee", "ann@work.org", 2),
                           ("Bo", "bo@x.y", 4), ("dependabot[bot]", "bot@x.y", 9), ("Cy", "cy@x.y", 1)])
    members = members_from_history(path, top=2)
    assert members == [{"member_id": "Ann Lee", "emails": ["ann@home.org", "ann@work.org"]}, {"member_id": "Bo", "emails": ["bo@x.y"]}]
    valid(members, path)


def test_an_email_is_never_given_to_two_members(tmp_path):
    """Three names share one placeholder e-mail: they are three people but only one can own the e-mail."""
    path = repo(tmp_path, [("Ann", "none@none", 6), ("Bo", "none@none", 4), ("Cy", "none@none", 2), ("Di", "di@x.y", 3)])
    members = members_from_history(path)
    emails = [e for m in members for e in m["emails"]]
    assert len(emails) == len(set(emails))
    assert [m["member_id"] for m in members] == ["Ann", "Di"]          # Bo and Cy have no e-mail of their own: unmapped
    valid(members, path)


def test_top_limits_the_list_and_empty_repository(tmp_path):
    path = repo(tmp_path, [(f"P{i}", f"p{i}@x.y", 10 - i) for i in range(5)])
    assert [m["member_id"] for m in members_from_history(path, top=3)] == ["P0", "P1", "P2"]
    from tests.helpers import init_repo
    assert members_from_history(str(init_repo(tmp_path / "e"))) == []


def test_a_name_that_contains_bot_inside_a_word_is_a_person(tmp_path):
    path = repo(tmp_path, [("Abbott Smith", "abbott@x.y", 3), ("Robot Fan", "rf@x.y", 2)])
    assert [m["member_id"] for m in members_from_history(path)] == ["Abbott Smith", "Robot Fan"]
