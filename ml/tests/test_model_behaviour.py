"""
The ten model-behaviour tests of the plan (section 9.2): change a repository in a known way and check how the
scores must change. They run against the service (FairShare-Lite now; set FAIRSHARE_MODEL_DIR to a trained model
to run exactly the same tests against it).
"""
import copy
import json

import pytest

from fairshare_ml import service
from fairshare_ml.benchmark.gaming import Record, apply_transform, final_state, load_history, write_history
from fairshare_ml.benchmark.injection import remove_real_work
from fairshare_ml.benchmark.reposim import members_for, simulate, write_repo
from fairshare_ml.scoring.training_data import injection_for_margin, truth_shares
from tests.helpers import init_repo

pytestmark = pytest.mark.slow
PROFILES = ["steady", "heavy_lifter", "reviewer", "steady"]
SEED, WEEKS, MARGIN = 21, 6, 0.05


def request_for(sim, repo):
    return {"team_id": "t", "repo_path": str(repo), "members": members_for(sim)}


def shares(request):
    return [m["share"] for m in service.analyze(request)["members"]]


@pytest.fixture(scope="module")
def sim():
    return simulate(PROFILES, SEED, weeks=WEEKS, independent=True)


@pytest.fixture(scope="module")
def world(sim, tmp_path_factory):
    folder = tmp_path_factory.mktemp("behaviour")
    repo = write_repo(sim, folder / "base")
    request = request_for(sim, repo)
    return folder, request, service.analyze(request)


def test_1_a_whitespace_only_commit_changes_nothing(world):
    folder, request, base = world
    records = load_history(request["repo_path"])
    path = next(p for p in sorted(final_state(records)) if p.endswith(".py") and p.startswith("src/"))
    text = final_state(records)[path] + b"\n\n    \n"
    later = max(r.when for r in records) + 3600
    repo = write_history(records + [Record("Person A", "person0@sim.test", later, "tidy", {path: text})], folder / "t1")
    after = service.analyze({**request, "repo_path": str(repo)})
    assert all(abs(a["share"] - b["share"]) < 0.01 for a, b in zip(after["members"], base["members"]))


def test_2_splitting_a_commit_into_ten_changes_nothing(world):
    folder, request, base = world
    repo = apply_transform(request["repo_path"], folder / "t2", "T1", "person1@sim.test")
    after = service.analyze({**request, "repo_path": str(repo)})
    assert all(abs(a["share"] - b["share"]) < 0.01 for a, b in zip(after["members"], base["members"]))


def test_3_renaming_identifiers_changes_nothing(world):
    folder, request, base = world
    repo = apply_transform(request["repo_path"], folder / "t3", "T4", "person0@sim.test")
    after = service.analyze({**request, "repo_path": str(repo)})
    assert abs(after["members"][0]["share"] - base["members"][0]["share"]) < 0.01


def test_4_new_real_work_raises_the_share_by_at_least_the_margin(sim, world):
    folder, request, base = world
    person = 2
    plus = injection_for_margin(sim, person, MARGIN, seed=1)
    assert truth_shares(plus)[person] - truth_shares(sim)[person] >= MARGIN              # the injected work is worth the margin
    repo = write_repo(plus, folder / "t4")
    after = service.analyze(request_for(plus, repo))
    assert after["members"][person]["share"] - base["members"][person]["share"] >= MARGIN - 1e-9


def test_5_removing_someones_substantive_commits_lowers_their_share(world):
    folder, request, base = world
    minus = remove_real_work(PROFILES, SEED, 1, weeks=WEEKS)
    repo = write_repo(minus, folder / "t5")
    after = service.analyze(request_for(minus, repo))
    assert after["members"][1]["share"] < base["members"][1]["share"] - MARGIN


def test_6_two_people_swapping_names_and_emails_swap_their_shares(world):
    _, request, base = world
    swapped = copy.deepcopy(request)
    swapped["members"][0]["emails"], swapped["members"][3]["emails"] = request["members"][3]["emails"], request["members"][0]["emails"]
    after = service.analyze(swapped)
    old, new = [m["share"] for m in base["members"]], [m["share"] for m in after["members"]]
    assert new[0] == pytest.approx(old[3], abs=1e-9) and new[3] == pytest.approx(old[0], abs=1e-9)
    assert new[1] == pytest.approx(old[1], abs=1e-9) and new[2] == pytest.approx(old[2], abs=1e-9)


def test_7_a_bot_account_changes_nobodys_share(world):
    folder, request, base = world
    records = load_history(request["repo_path"])
    bot = Record("dependabot[bot]", "49699333+dependabot[bot]@users.noreply.github.com", max(r.when for r in records) + 60, "Bump deps", {"requirements.txt": b"x==1\n"})
    repo = write_history(records + [bot], folder / "t7")
    after = service.analyze({**request, "repo_path": str(repo)})
    assert [m["share"] for m in after["members"]] == [m["share"] for m in base["members"]] and "unmapped_authors" not in after["warnings"]


def test_8_the_same_input_twice_gives_identical_output(world):
    _, request, base = world
    assert json.dumps(service.analyze(request), sort_keys=True) == json.dumps(base, sort_keys=True)


def test_9_a_team_of_one_has_share_exactly_one(tmp_path):
    sim = simulate(["steady"], 3, weeks=4)
    result = service.analyze(request_for(sim, write_repo(sim, tmp_path / "r")))
    assert [m["share"] for m in result["members"]] == pytest.approx([1.0]) and result["warnings"] == []


def test_10_an_empty_repository_or_a_single_commit_gives_insufficient_data_not_a_crash(tmp_path):
    members = [{"member_id": "a", "emails": ["a@x.y"]}, {"member_id": "b", "emails": ["b@x.y"]}]
    empty = service.analyze({"team_id": "t", "repo_path": str(init_repo(tmp_path / "empty")), "members": members})
    one = service.analyze({"team_id": "t", "repo_path": str(write_history([Record("A", "a@x.y", 1_700_000_000, "first", {"f.py": b"x = 1\n"})], tmp_path / "one")), "members": members})
    for result in (empty, one):
        assert "insufficient_data" in result["warnings"] and all(m["share"] == 0 for m in result["members"])
