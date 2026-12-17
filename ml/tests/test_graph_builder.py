import copy
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from fairshare_ml.benchmark.gaming import apply_transform
from fairshare_ml.benchmark.injection import inject_real_work
from fairshare_ml.benchmark.reposim import members_for, simulate, write_repo
from fairshare_ml.benchmark.reviews import pull_requests_for, reviews_for
from fairshare_ml.cleaning.read_commits import read_commits
from fairshare_ml.early_warning.snapshots import week_cutoffs
from fairshare_ml.graph.graph_builder import (
    COMMIT_FEATURES, EDGE_TYPES, NODE_FEATURES, NODE_TYPES, RepoGraph, build_graph, build_weekly_graphs, write_graphs,
)
from tests.helpers import init_repo

AUTHORED, MODIFIES, OPENED, REVIEWED, CONTAINS, CLOSES, DEPENDS, COEDITS = EDGE_TYPES
GAMER = "person2@sim.test"

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def sim():
    return inject_real_work(simulate(["steady", "heavy_lifter", "reviewer", "free_rider"], 5, weeks=4), 3)


@pytest.fixture(scope="module")
def repo(sim, tmp_path_factory):
    return str(write_repo(sim, tmp_path_factory.mktemp("graph") / "repo"))


@pytest.fixture(scope="module")
def request_(sim, repo):
    return {"team_id": "t", "repo_path": repo, "members": members_for(sim),
            "reviews": reviews_for(sim), "pull_requests": pull_requests_for(sim, repo)}


@pytest.fixture(scope="module")
def graph(request_):
    return build_graph(request_)


class TestShapes:
    def test_every_array_matches_its_names(self, graph):
        for t in NODE_TYPES:
            n = graph.num_nodes(t)
            assert graph.x[t].shape == (n, len(NODE_FEATURES[t])) and graph.x[t].dtype == np.float32
            assert graph.x_names[t] == NODE_FEATURES[t] and len(graph.x_names[t]) == graph.x[t].shape[1]
            assert graph.node_week[t].shape == (n,) and np.isfinite(graph.x[t]).all()
        assert graph.semantic.shape == (graph.num_nodes("commit"), 0)
        for e in EDGE_TYPES:
            src, _, dst = e
            index, times = graph.edge_index[e], graph.edge_time[e]
            assert index.shape[0] == 2 and times.shape == (index.shape[1],) and index.dtype == np.int64
            if index.size:
                assert index[0].max() < graph.num_nodes(src) and index[1].max() < graph.num_nodes(dst) and index.min() >= 0
            if e in graph.edge_attr:
                assert graph.edge_attr[e].shape == (index.shape[1], len(graph.edge_attr_names[e]))

    def test_developers_carry_no_identity(self, graph, request_):
        assert graph.node_ids["developer"] == [m["member_id"] for m in request_["members"]]
        assert (graph.x["developer"] == 1.0).all() and graph.x["developer"].shape[1] == 1

    def test_commit_features_are_the_documented_ones(self, graph):
        assert graph.x["commit"].shape[1] == len(COMMIT_FEATURES) == 18
        survival = graph.x["commit"][:, COMMIT_FEATURES.index("survival")]
        assert ((survival >= 0) & (survival <= 1)).all()
        assert (graph.node_week["commit"] >= 1).all() and (np.diff(graph.node_week["commit"]) >= 0).all()


class TestEdges:
    def test_each_commit_has_exactly_one_author(self, graph):
        edges = graph.edge_index[AUTHORED]
        assert sorted(edges[1]) == list(range(graph.num_nodes("commit")))

    def test_only_substantive_commits_by_team_members_are_nodes(self, graph, repo, request_):
        assert 0 < graph.num_nodes("commit") <= len(read_commits(repo))
        assert len(set(graph.node_ids["commit"])) == graph.num_nodes("commit")

    def test_the_injected_function_is_imported_by_two_files(self, graph):
        target = graph.node_ids["code_unit"].index("src/mod_5.py")
        edges = graph.edge_index[DEPENDS]
        assert (edges[1] == target).sum() == 2 and (edges[0] == target).sum() == 0
        dependants = graph.x["code_unit"][target][NODE_FEATURES["code_unit"].index("log_dependants")]
        assert dependants == pytest.approx(np.log1p(2))

    def test_modifies_edges_reach_the_files_that_were_changed(self, graph):
        index = graph.edge_index[MODIFIES]
        commit_of = {graph.node_ids["commit"][c]: set() for c in range(graph.num_nodes("commit"))}
        for c, u in index.T:
            commit_of[graph.node_ids["commit"][c]].add(graph.node_ids["code_unit"][u])
        last = graph.node_ids["commit"][-1]
        assert commit_of[last] and all(p.startswith("src/") for p in commit_of[last])
        assert graph.edge_attr[MODIFIES].min() >= 0

    def test_pull_requests_reviews_and_contained_commits(self, graph, sim):
        assert graph.num_edges(OPENED) == graph.num_nodes("pull_request") == len(sim.reviews)
        assert graph.num_edges(REVIEWED) == len(sim.reviews) and graph.warnings == []
        assert (graph.edge_attr[REVIEWED] >= 1).all()
        injected = graph.node_ids["pull_request"].index(str(sim.pull_requests[0]["commits"][-1]))
        contained = graph.edge_index[CONTAINS]
        assert (contained[0] == injected).sum() == 3
        merged = graph.x["pull_request"][:, NODE_FEATURES["pull_request"].index("merged")]
        assert (merged == 1).all()

    def test_coedits_go_both_ways_with_the_same_time(self, graph):
        edges, times = graph.edge_index[COEDITS], graph.edge_time[COEDITS]
        forward = {(a, b, t) for (a, b), t in zip(edges.T.tolist(), times.tolist())}
        assert forward and all((b, a, t) in forward for a, b, t in forward)
        assert not any(a == b for a, b, _ in forward)

    def test_edges_are_timestamped_in_seconds(self, graph):
        times = graph.edge_time[AUTHORED]
        assert times.min() > 1_600_000_000 and times.max() < 2_000_000_000


class TestIdentityBlind:
    def test_swapping_two_people_swaps_only_their_edges(self, request_, graph):
        swapped = copy.deepcopy(request_)
        swapped["members"][0]["emails"], swapped["members"][1]["emails"] = (
            request_["members"][1]["emails"], request_["members"][0]["emails"])
        other = build_graph(swapped)
        assert other.node_ids["commit"] == graph.node_ids["commit"]
        assert np.array_equal(other.x["commit"], graph.x["commit"])
        swap = np.array([1, 0, 2, 3])
        assert np.array_equal(other.edge_index[AUTHORED][0], swap[graph.edge_index[AUTHORED][0]])
        assert np.array_equal(other.edge_index[AUTHORED][1], graph.edge_index[AUTHORED][1])


class TestGithubData:
    def test_reviews_of_unknown_pull_requests_are_listed_not_used(self, request_):
        plain = {k: v for k, v in request_.items() if k != "pull_requests"}
        g = build_graph(plain)
        assert g.num_nodes("pull_request") == 0 and g.num_edges(REVIEWED) == 0
        assert len(g.warnings) == len(request_["reviews"]) and "unknown pull request" in g.warnings[0]

    def test_issues_closing_edges_and_time_cutoff(self, request_, repo):
        commits = read_commits(repo)
        t0 = commits[0]["author_date"]
        req = copy.deepcopy(request_)
        req["issues"] = [
            {"number": 1, "author": "m_0", "labels": ["Bug"], "opened_at": t0.isoformat(), "closed_at": None},
            {"number": 2, "author": "m_1", "labels": ["enhancement"], "opened_at": (t0 + timedelta(days=1)).isoformat(),
             "closed_at": (t0 + timedelta(days=2)).isoformat()},
            {"number": 3, "author": "m_1", "labels": ["docs"], "opened_at": (t0 + timedelta(days=400)).isoformat(), "closed_at": None},
        ]
        req["pull_requests"][0]["closes"] = [1, 2, 3, 99]
        g = build_graph(req, as_of=commits[-1]["author_date"])
        assert g.node_ids["issue"] == ["1", "2"]                       # issue 3 happens after the cutoff
        assert build_graph(req).node_ids["issue"] == ["1", "2", "3"]  # no cutoff: everything counts
        names = NODE_FEATURES["issue"]
        assert g.x["issue"][0][names.index("bug")] == 1 and g.x["issue"][1][names.index("feature")] == 1
        assert g.x["issue"][:, names.index("closed")].tolist() == [0.0, 1.0]
        assert g.num_edges(CLOSES) == 2

    def test_later_events_are_ignored_as_of_an_earlier_time(self, request_, repo):
        start = read_commits(repo)[0]["author_date"]
        g = build_graph(request_, as_of=start - timedelta(days=1))
        assert g.num_nodes("pull_request") == 0 and len(g.warnings) == len(request_["reviews"])

    def test_merge_after_as_of_counts_as_open(self, request_, repo):
        req = copy.deepcopy(request_)
        pr = req["pull_requests"][0]
        opened = datetime.fromisoformat(pr["opened_at"])
        pr["merged_at"] = (opened + timedelta(days=30)).isoformat()
        g = build_graph(req, as_of=opened + timedelta(days=1))
        row = g.x["pull_request"][g.node_ids["pull_request"].index(str(pr["number"]))]
        assert row[NODE_FEATURES["pull_request"].index("merged")] == 0 and row[NODE_FEATURES["pull_request"].index("is_open")] == 1

    @pytest.mark.parametrize("field, value", [
        ("pull_requests", "nope"), ("pull_requests", [5]), ("pull_requests", [{"number": 1}]),
        ("pull_requests", [{"number": "1", "author": "m_0", "opened_at": "2026-01-01T00:00:00"}]),
        ("pull_requests", [{"number": 1, "author": "m_0", "opened_at": "yesterday"}]),
        ("issues", [{"number": 1, "author": "m_0"}]), ("reviews", [{"pr": 1}]),
    ])
    def test_malformed_lists_are_rejected(self, request_, field, value):
        with pytest.raises(ValueError):
            build_graph({**request_, field: value})


@pytest.fixture(scope="module")
def weekly(request_):
    return build_weekly_graphs(request_)


class TestWeekly:
    def test_one_graph_per_week_growing_over_time(self, weekly, repo, graph):
        assert [g.week for g in weekly] == [w for w, _ in week_cutoffs(read_commits(repo))]
        counts = [g.num_nodes("commit") for g in weekly]
        assert counts == sorted(counts) and counts[-1] == graph.num_nodes("commit")
        assert weekly[-1].node_ids["commit"] == graph.node_ids["commit"]
        assert [g.as_of for g in weekly] == sorted(g.as_of for g in weekly)

    def test_a_week_only_contains_that_weeks_past(self, weekly):
        for g in weekly:
            assert g.node_week["commit"].max() <= g.week
            assert g.node_week["pull_request"].max(initial=0) <= g.week

def test_survival_does_not_peek_at_future_code(tmp_path):
    from fairshare_ml.benchmark.gaming import Record, write_history
    day = 86400
    t0 = 1_767_000_000
    body = lambda tag: "def f(x):\n" + "".join(f"    x = x + {tag}{i}\n" for i in range(9)) + "    return x\n"
    records = [
        Record("Al", "al@x.y", t0, "write f", {"src/a.py": body("1").encode()}),
        Record("Bo", "bo@x.y", t0 + 15 * day, "rewrite f", {"src/a.py": body("2").encode()}),
    ]
    repo = write_history(records, tmp_path / "r")
    req = {"team_id": "t", "repo_path": str(repo),
           "members": [{"member_id": "al", "emails": ["al@x.y"]}, {"member_id": "bo", "emails": ["bo@x.y"]}]}
    column = COMMIT_FEATURES.index("survival")
    weekly = build_weekly_graphs(req)
    assert [g.week for g in weekly] == [1, 2, 3]
    assert weekly[0].num_nodes("commit") == 1 and weekly[0].x["commit"][0, column] == 1.0
    assert weekly[1].x["commit"][0, column] == 1.0
    assert weekly[2].num_nodes("commit") == 2 and weekly[2].x["commit"][0, column] == pytest.approx(2 / 11)  # only def and return survive
    assert weekly[2].x["commit"][1, column] == 1.0


class TestSavingAndLoading:
    def test_npz_round_trip(self, graph, tmp_path):
        path = graph.save(tmp_path / "g.npz")
        back = RepoGraph.load_npz(path)
        assert back.node_ids == graph.node_ids and back.warnings == graph.warnings
        assert (back.team_id, back.as_of, back.week) == (graph.team_id, graph.as_of, graph.week)
        for t in NODE_TYPES:
            assert np.array_equal(back.x[t], graph.x[t]) and np.array_equal(back.node_week[t], graph.node_week[t])
        for e in EDGE_TYPES:
            assert np.array_equal(back.edge_index[e], graph.edge_index[e]) and np.array_equal(back.edge_time[e], graph.edge_time[e])
        assert back.edge_attr_names[MODIFIES] == graph.edge_attr_names[MODIFIES] and back.x_names == graph.x_names

    def test_bad_file_name(self, graph, tmp_path):
        with pytest.raises(ValueError, match="npz"):
            graph.save(tmp_path / "g.txt")

    def test_embeddings_are_stored_and_missing_ones_are_zero(self, request_, graph):
        shas = graph.node_ids["commit"]
        g = build_graph(request_, embeddings={shas[0]: np.arange(4.0), shas[1]: np.ones(4)})
        assert g.semantic.shape == (len(shas), 4) and g.semantic.dtype == np.float32
        assert g.semantic[0].tolist() == [0, 1, 2, 3] and (g.semantic[2:] == 0).all()

    def test_write_graphs_writes_the_repo_and_every_week(self, request_, tmp_path):
        paths = write_graphs(request_, tmp_path / "graphs", fmt="npz")
        assert [p.name for p in paths] == ["repo.npz", "week_1.npz", "week_2.npz", "week_3.npz", "week_4.npz"]
        assert RepoGraph.load_npz(paths[-1]).week == 4

    def test_heterodata_conversion(self, graph):
        try:
            import torch_geometric  # noqa: F401
        except Exception as error:  # missing, or installed but broken
            pytest.skip(f"torch_geometric is not usable here: {error}")
        data = graph.to_heterodata()
        assert data["commit"].x.shape == tuple(graph.x["commit"].shape)
        assert data[AUTHORED].edge_index.shape == tuple(graph.edge_index[AUTHORED].shape)
        assert data[MODIFIES].edge_attr.shape[1] == 2 and data["commit"].semantic.shape[1] == 0
        assert data["commit"].x_names == COMMIT_FEATURES and data.validate()
        assert data[DEPENDS].edge_time.dtype == data[AUTHORED].edge_index.dtype


class TestEdgeCases:
    def test_repository_without_commits(self, tmp_path):
        repo = init_repo(tmp_path / "empty")
        req = {"team_id": "t", "repo_path": str(repo), "members": [{"member_id": "m", "emails": ["a@b.c"]}]}
        g = build_graph(req)
        assert g.num_nodes("developer") == 1 and g.num_nodes("commit") == 0 and g.as_of == ""
        assert all(g.edge_index[e].shape == (2, 0) for e in EDGE_TYPES)
        assert RepoGraph.load_npz(g.save(tmp_path / "e.npz")).num_nodes("commit") == 0
        assert build_weekly_graphs(req) == []

    def test_include_flagged_adds_generated_commits(self, repo, request_, tmp_path):
        gamed = apply_transform(repo, tmp_path / "t7", "T7", GAMER)
        req = {**request_, "repo_path": str(gamed)}
        req.pop("pull_requests"), req.pop("reviews")
        assert build_graph(req, include_flagged=True).num_nodes("commit") == build_graph(req).num_nodes("commit") + 4

    def test_boilerplate_dump_shows_up_as_files_nobody_depends_on(self, repo, request_, tmp_path, graph):
        gamed = apply_transform(repo, tmp_path / "t5", "T5", GAMER)
        req = {**request_, "repo_path": str(gamed)}
        req.pop("pull_requests"), req.pop("reviews")
        g = build_graph(req)
        new_files = [i for i, p in enumerate(g.node_ids["code_unit"]) if p.startswith("src/boilerplate_")]
        assert len(new_files) == 3
        names = NODE_FEATURES["code_unit"]
        assert (g.x["code_unit"][new_files][:, names.index("log_dependants")] == 0).all()
        reach_col = COMMIT_FEATURES.index("reach")
        assert (g.x["commit"][-3:, reach_col] == 0).all()
