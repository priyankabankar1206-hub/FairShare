import pytest

from fairshare_ml.benchmark.injection import inject_real_work
from fairshare_ml.benchmark.reposim import ground_truth, members_for, simulate, write_repo
from fairshare_ml.cleaning.extended import extract_extended_features
from fairshare_ml.inference import analyze_repository

TEAM = ["steady", "heavy_lifter", "reviewer", "free_rider"]


@pytest.fixture(scope="module")
def sim():
    return simulate(TEAM, 5)


def effort(sim, person):
    return ground_truth(sim)[person]


def test_original_simulation_is_not_changed(sim):
    commits, functions = len(sim.commits), len(sim.functions)
    inject_real_work(sim, 3)
    assert (len(sim.commits), len(sim.functions), sim.pull_requests) == (commits, functions, [])


def test_ground_truth_gains_exactly_the_injected_effort(sim):
    plus = inject_real_work(sim, 3, seed=1, complexity=6)
    before, after = ground_truth(sim), ground_truth(plus)
    assert after[3]["code"] - before[3]["code"] == 6.0
    assert after[3]["test"] - before[3]["test"] == 1.0
    assert sum(r["review"] for r in after) - sum(r["review"] for r in before) == 1.0
    assert after[3]["total_share"] > before[3]["total_share"]
    assert all(after[i]["git_effort"] == before[i]["git_effort"] for i in range(3))


def test_pull_request_record_and_reviewer(sim):
    plus = inject_real_work(sim, 3, seed=2)
    pr = plus.pull_requests[0]
    assert pr["author"] == 3 and pr["merged"] and pr["number"] == 1 and len(pr["commits"]) == 3
    assert pr["reviewers"][0] != 3 and plus.reviews[-1]["reviewer"] == pr["reviewers"][0]
    assert plus.commits[pr["commits"][0]].when > max(c.when for c in sim.commits)


def test_same_seed_same_result_and_second_injection_gets_a_new_module(sim):
    a, b = inject_real_work(sim, 3, seed=4), inject_real_work(sim, 3, seed=4)
    assert [c.changes for c in a.commits] == [c.changes for c in b.commits]
    twice = inject_real_work(a, 2, seed=5)
    assert twice.pull_requests[1]["number"] == 2
    assert set(twice.commits[-3].changes) != set(a.commits[-3].changes)


def test_the_repository_shows_reach_tests_and_a_higher_lite_share(sim, tmp_path):
    plus = inject_real_work(sim, 3, seed=1)
    shares = []
    for name, s in (("g", sim), ("gplus", plus)):
        repo = write_repo(s, tmp_path / name)
        shares.append(analyze_repository({"team_id": "t", "repo_path": str(repo), "members": members_for(s)}))
    assert shares[1]["members"][3]["share"] > shares[0]["members"][3]["share"]
    assert shares[1]["imbalance"]["gini"] != shares[0]["imbalance"]["gini"]
    table = extract_extended_features(str(tmp_path / "gplus"))
    new_code, new_test, new_use = (table.iloc[i] for i in (-3, -2, -1))
    assert new_code["new_branches"] == 5 and new_code["reach"] == 2
    assert new_test["new_test_functions"] == 1 and new_test["new_assertions"] == 1
    assert new_use["flag"] == "substantive"


def test_importers_set_the_reach(sim, tmp_path):
    repo = write_repo(inject_real_work(sim, 3, importers=1), tmp_path / "r")
    assert extract_extended_features(str(repo)).iloc[-3]["reach"] == 1


@pytest.mark.parametrize("kwargs, message", [
    ({"person": 9}, "unknown person"),
    ({"person": -1}, "unknown person"),
    ({"person": 0, "complexity": 1}, "complexity"),
    ({"person": 0, "importers": 99}, "existing source files"),
])
def test_bad_arguments(sim, kwargs, message):
    with pytest.raises(ValueError, match=message):
        inject_real_work(sim, **kwargs)


def test_team_of_one_has_no_reviewer():
    with pytest.raises(ValueError, match="reviewer"):
        inject_real_work(simulate(["steady"], 1), 0)


class TestRemovalMirror:
    PROFILES = ["steady", "heavy_lifter", "reviewer", "free_rider"]

    def test_default_simulation_is_unchanged_by_the_new_options(self):
        a, b = simulate(self.PROFILES, 5, weeks=3), simulate(self.PROFILES, 5, weeks=3)
        assert [c.changes for c in a.commits] == [c.changes for c in b.commits]

    def test_independent_mode_is_deterministic_and_differs_from_the_classic_stream(self):
        a = simulate(self.PROFILES, 5, weeks=3, independent=True)
        b = simulate(self.PROFILES, 5, weeks=3, independent=True)
        assert [c.changes for c in a.commits] == [c.changes for c in b.commits]
        assert [c.when for c in a.commits] == [c.when for c in simulate(self.PROFILES, 5, weeks=3).commits]  # same events

    def test_removing_all_work_gives_the_person_no_substantive_commits(self):
        from fairshare_ml.benchmark.injection import remove_real_work
        base = simulate(self.PROFILES, 5, weeks=4, independent=True)
        minus = remove_real_work(self.PROFILES, 5, 1, weeks=4)
        assert len(minus.commits) < len(base.commits)
        assert ground_truth(minus)[1]["total_share"] < 0.1 < ground_truth(base)[1]["total_share"]
        assert not any(f.author == 1 and f.alive and f.kind in ("code", "test") for f in minus.functions)
        assert all(c.author != 1 or c.message not in ("Add feature code", "Add tests", "Update docs") for c in minus.commits)

    def test_a_fraction_removes_some_of_it(self):
        from fairshare_ml.benchmark.injection import remove_real_work
        base = simulate(self.PROFILES, 5, weeks=4, independent=True)
        half = remove_real_work(self.PROFILES, 5, 1, weeks=4, fraction=0.5)
        full = remove_real_work(self.PROFILES, 5, 1, weeks=4, fraction=1.0)
        share = lambda s: ground_truth(s)[1]["git_effort"]
        assert share(full) < share(half) < share(base)

    def test_other_people_keep_their_events(self):
        from fairshare_ml.benchmark.injection import remove_real_work
        base = simulate(self.PROFILES, 5, weeks=4, independent=True)
        minus = remove_real_work(self.PROFILES, 5, 1, weeks=4)
        times = lambda s, who: [c.when for c in s.commits if c.author == who]
        for other in (0, 2, 3):
            assert set(times(minus, other)) <= set(times(base, other))
            assert len(times(minus, other)) >= 0.7 * len(times(base, other))

    def test_bad_arguments(self):
        with pytest.raises(ValueError, match="independent"):
            simulate(self.PROFILES, 1, omit_person=0)
        with pytest.raises(ValueError, match="unknown person"):
            simulate(self.PROFILES, 1, independent=True, omit_person=9)
        with pytest.raises(ValueError, match="between 0 and 1"):
            simulate(self.PROFILES, 1, independent=True, omit_person=0, omit_fraction=1.5)
