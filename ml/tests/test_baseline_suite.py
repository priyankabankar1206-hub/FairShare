import pandas as pd
import pytest

from fairshare_ml.benchmark.gaming import Record, write_history
from fairshare_ml.benchmark.reposim import members_for, simulate, write_repo
from fairshare_ml.benchmark.reviews import pull_requests_for, reviews_for
from fairshare_ml.cleaning.read_commits import read_commits
from fairshare_ml.graph.graph_builder import build_graph
from fairshare_ml.inference import analyze_repository
from fairshare_ml.scoring.baseline_suite import (
    B5_WEIGHTS, BASELINES, centrality_shares, collaboration_graph, compute_all, effective_added_lines, to_shares,
)
from fairshare_ml.scoring.baselines import compute_baseline_shares

DAY = 86400
T0 = 1_767_000_000


def history(tmp_path, records):
    return str(write_history(records, tmp_path / "repo"))


def members(*pairs):
    return [{"member_id": m, "emails": [e]} for m, e in pairs]


class TestToShares:
    def test_shares_and_empty_total(self):
        assert to_shares(pd.Series([3.0, 1.0])).tolist() == [0.75, 0.25]
        assert to_shares(pd.Series([0.0, 0.0])).tolist() == [0.0, 0.0]


class TestB3:
    def test_blank_comment_moved_generated_and_binary_lines_do_not_count(self, tmp_path):
        records = [
            Record("A", "a@x.y", T0, "first", {"src/a.py": b"x = 1\n\n# comment\n    \n// c\ny = 2\n"}),
            Record("B", "b@x.y", T0 + DAY, "reindent", {"src/a.py": b"    x = 1\n\n# comment\n    \n// c\ny = 2\n"}),
            Record("B", "b@x.y", T0 + 2 * DAY, "other files", {
                "README.md": b"# Title\n\nSome text\n", "package-lock.json": b'{"a": 1}\n' * 20, "logo.png": b"\x89PNG\x00\xff\xfe\x01"}),
            Record("A", "a@x.y", T0 + 3 * DAY, "real change", {"src/a.py": b"    x = 1\n\n# comment\n    \n// c\ny = 2\nz = x + y\nw = z * 2\n"}),
        ]
        repo = history(tmp_path, records)
        shas = [c["hash"] for c in read_commits(repo)]
        counts = effective_added_lines(repo)
        assert [counts[s] for s in shas] == [2, 0, 2, 2]          # README: '# Title' (not code) and 'Some text'

    def test_a_removed_line_cancels_only_one_added_copy(self, tmp_path):
        records = [
            Record("A", "a@x.y", T0, "a", {"f.py": b"a = 1\nb = 2\n"}),
            Record("A", "a@x.y", T0 + DAY, "b", {"f.py": b"a = 1\n  b = 2\n  b = 2\n"}),
        ]
        repo = history(tmp_path, records)
        counts = effective_added_lines(repo)
        assert [counts[c["hash"]] for c in read_commits(repo)] == [2, 1]

    def test_empty_repository(self, tmp_path):
        from tests.helpers import init_repo
        assert effective_added_lines(str(init_repo(tmp_path / "e"))) == {}


class TestB5:
    def test_weights(self, tmp_path):
        records = [Record("A", "a@x.y", T0 + i * DAY, "c", {"f.py": f"x = {i}\n".encode()}) for i in range(3)]
        records += [Record("B", "b@x.y", T0 + 9 * DAY, "c", {"g.py": b"y = 1\n"})]
        request = {"team_id": "t", "repo_path": history(tmp_path, records), "members": members(("a", "a@x.y"), ("b", "b@x.y")),
                   "pull_requests": [{"number": 1, "author": "b", "opened_at": "2026-01-01T00:00:00"}],
                   "reviews": [{"pr": 1, "reviewer": "a", "author": "b", "comments": 1, "state": "approved"}],
                   "issues": [{"number": 1, "author": "b", "opened_at": "2026-01-01T00:00:00"}]}
        a = 3 * B5_WEIGHTS["commit"] + B5_WEIGHTS["review"]
        b = B5_WEIGHTS["commit"] + B5_WEIGHTS["pull_request"] + B5_WEIGHTS["issue"]
        table = compute_all(request)
        assert table["b5"].tolist() == pytest.approx([a / (a + b), b / (a + b)])

    def test_without_extra_data_it_is_the_commit_share(self, tmp_path):
        records = [Record("A", "a@x.y", T0, "c", {"f.py": b"x = 1\n"}), Record("B", "b@x.y", T0 + DAY, "c", {"g.py": b"y = 1\n"}),
                   Record("B", "b@x.y", T0 + 2 * DAY, "c", {"g.py": b"y = 2\n"})]
        table = compute_all({"team_id": "t", "repo_path": history(tmp_path, records), "members": members(("a", "a@x.y"), ("b", "b@x.y"))})
        assert table["b5"].tolist() == pytest.approx([1 / 3, 2 / 3])
        assert table["b1"].tolist() == pytest.approx([1 / 3, 2 / 3])


class TestB6:
    def chain(self, tmp_path):
        """A and B edit f.py 20 days apart, B and C 20 days apart, A and C 40 days apart: a path A - B - C."""
        records = [Record(n, f"{n}@x.y", T0 + d * DAY, "edit", {"f.py": f"v = {d}\n".encode()}) for n, d in (("a", 0), ("b", 20), ("c", 40))]
        return {"team_id": "t", "repo_path": history(tmp_path, records),
                "members": members(("a", "a@x.y"), ("b", "b@x.y"), ("c", "c@x.y"))}

    def test_graph_and_centrality(self, tmp_path):
        request = self.chain(tmp_path)
        graph = build_graph(request)
        network = collaboration_graph(graph)
        assert sorted(map(sorted, network.edges)) == [["a", "b"], ["b", "c"]]
        shares = centrality_shares(graph)
        assert shares["b6_betweenness"].tolist() == [0.0, 1.0, 0.0]              # B sits between the others
        assert shares["b6"].sum() == pytest.approx(1.0) and shares["b6"]["b"] == shares["b6"].max()

    def test_review_links_count_and_isolated_people_get_little(self, tmp_path):
        request = self.chain(tmp_path)
        request["members"] += members(("d", "d@x.y"))
        request["pull_requests"] = [{"number": 7, "author": "c", "opened_at": "2026-01-01T00:00:00"}]
        request["reviews"] = [{"pr": 7, "reviewer": "d", "author": "c", "comments": 2, "state": "approved"}]
        network = collaboration_graph(build_graph(request))
        assert network.has_edge("d", "c") and network["d"]["c"]["weight"] == 1

    def test_nobody_linked_gives_equal_pagerank_and_zero_betweenness(self, tmp_path):
        records = [Record("a", "a@x.y", T0, "c", {"f.py": b"x = 1\n"}), Record("b", "b@x.y", T0 + 90 * DAY, "c", {"f.py": b"x = 2\n"})]
        request = {"team_id": "t", "repo_path": history(tmp_path, records), "members": members(("a", "a@x.y"), ("b", "b@x.y"))}
        shares = centrality_shares(build_graph(request))
        assert shares["b6"].tolist() == [0.5, 0.5] and shares["b6_betweenness"].tolist() == [0.0, 0.0]


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    sim = simulate(["steady", "heavy_lifter", "reviewer", "free_rider"], 5, weeks=3)
    repo = str(write_repo(sim, tmp_path_factory.mktemp("suite") / "repo"))
    request = {"team_id": "t", "repo_path": repo, "members": members_for(sim),
               "reviews": reviews_for(sim), "pull_requests": pull_requests_for(sim, repo)}
    return request, compute_all(request)


class TestComputeAll:
    def test_shape_order_and_sums(self, setup):
        request, table = setup
        assert list(table.index) == [m["member_id"] for m in request["members"]] and list(table.columns) == list(BASELINES)
        for column in table.columns:
            assert table[column].sum() == pytest.approx(1.0, abs=1e-6) or table[column].sum() == 0.0, column
        assert (table >= 0).all().all() and table.attrs["model_version"] == "lite-0.2"

    def test_b1_b2_b4_agree_with_the_existing_baseline_function(self, setup):
        request, table = setup
        frame = pd.DataFrame(read_commits(request["repo_path"]))
        expected = compute_baseline_shares(frame).set_index("author_email")
        for member in request["members"]:
            email, row = member["emails"][0], table.loc[member["member_id"]]
            if email not in expected.index:                      # no commits: nothing to count
                assert (row["b1"], row["b2"], row["b4"]) == (0.0, 0.0, 0.0)
                continue
            assert row["b1"] == pytest.approx(expected.loc[email, "b1_share"])
            assert row["b2"] == pytest.approx(expected.loc[email, "b2_share"])
            assert row["b4"] == pytest.approx(expected.loc[email, "b4_share"])

    def test_b7_is_lite(self, setup):
        request, table = setup
        assert table["b7"].tolist() == pytest.approx([m["share"] for m in analyze_repository(request)["members"]])

    def test_the_reviewer_profile_shows_up_in_the_review_aware_baselines(self, setup):
        _, table = setup
        assert table.loc["m_2", "b5"] > table.loc["m_2", "b1"]          # B5 pays for reviews, B1 does not

    def test_people_outside_the_team_are_ignored(self, setup):
        request, table = setup
        smaller = compute_all({**request, "members": request["members"][:2]})
        assert smaller["b1"].sum() == pytest.approx(1.0) and len(smaller) == 2

    def test_repository_without_commits(self, tmp_path):
        from tests.helpers import init_repo
        table = compute_all({"team_id": "t", "repo_path": str(init_repo(tmp_path / "e")), "members": members(("a", "a@x.y"), ("b", "b@x.y"))})
        assert table[["b1", "b2", "b3", "b4", "b5", "b7"]].to_numpy().sum() == 0 and table["b6"].tolist() == [0.5, 0.5]


class TestRunner:
    def test_members_are_merged_by_name_and_bots_dropped(self, tmp_path):
        import run_baselines
        records = [Record("Ann Lee", "ann@home.org", T0, "c", {"a.py": b"1\n"}), Record("Ann Lee", "ann@work.org", T0 + DAY, "c", {"a.py": b"2\n"}),
                   Record("Bo", "bo@x.y", T0 + 2 * DAY, "c", {"b.py": b"1\n"}), Record("dependabot[bot]", "bot@x.y", T0 + 3 * DAY, "c", {"c.py": b"1\n"}),
                   Record("Cy", "cy@x.y", T0 + 4 * DAY, "c", {"d.py": b"1\n"})]
        found = run_baselines.members_from_history(history(tmp_path, records), top=2)
        assert found == [{"member_id": "Ann Lee", "emails": ["ann@home.org", "ann@work.org"]}, {"member_id": "Bo", "emails": ["bo@x.y"]}]
