from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from fairshare_ml.benchmark.reposim import members_for, simulate, write_repo
from fairshare_ml.benchmark.reviews import reviews_for
from fairshare_ml.inference import analyze_repository
from fairshare_ml.scoring.lite import score_members_with_reviews
from fairshare_ml.scoring.review import (
    COMMENT_CREDIT, COORD_WEIGHT, MAX_COMMENTS, REVIEW_BASE, check_reviews, coordination_links,
    counted_reviews, review_and_coordination, review_points, rubber_stampers,
)

IDS = ["m_0", "m_1", "m_2"]


def rv(pr, reviewer, author, comments=2, state="approved"):
    return {"pr": pr, "reviewer": reviewer, "author": author, "comments": comments, "state": state}


class TestCounting:
    def test_only_valid_reviews_count_once(self):
        reviews = [
            rv(1, "m_1", "m_0"), rv(1, "m_1", "m_0"),          # duplicate (same pr, same reviewer)
            rv(2, "m_1", "m_1"),                                # self-review
            rv(3, "m_9", "m_0"), rv(4, "m_1", "m_9"),           # not team members
            rv(5, "m_1", "m_0", state="pending"), rv(6, "m_1", "m_0", state="dismissed"),
            rv(7, "m_2", "m_0", state="COMMENTED"),
        ]
        assert [(r["pr"], r["reviewer"]) for r in counted_reviews(reviews, IDS)] == [(1, "m_1"), (7, "m_2")]

    def test_points_and_comment_cap(self):
        pts = review_points([rv(1, "m_1", "m_0", comments=2), rv(2, "m_2", "m_0", comments=99)], IDS)
        assert pts["m_1"] == REVIEW_BASE + 2 * COMMENT_CREDIT
        assert pts["m_2"] == REVIEW_BASE + MAX_COMMENTS * COMMENT_CREDIT
        assert pts["m_0"] == 0.0 and list(pts.index) == IDS

    def test_rubber_stamp_needs_three_silent_approvals(self):
        silent = [rv(i, "m_1", "m_0", comments=0) for i in range(3)]
        assert rubber_stampers(silent, IDS) == {"m_1"}
        assert rubber_stampers(silent[:2], IDS) == set()
        assert rubber_stampers(silent + [rv(9, "m_1", "m_0", comments=1)], IDS) == set()
        assert rubber_stampers(silent + [rv(9, "m_1", "m_0", comments=0, state="commented")], IDS) == set()


class TestCoordination:
    T0 = datetime(2026, 1, 5, tzinfo=timezone.utc)

    def frames(self, edits):
        """edits: [(hash, member, path, days_after_start)]"""
        counted = pd.DataFrame({"hash": [e[0] for e in edits], "member_id": [e[1] for e in edits]})
        changes = pd.DataFrame({"hash": [e[0] for e in edits], "path": [e[2] for e in edits]})
        dates = {e[0]: self.T0 + timedelta(days=e[3]) for e in edits}
        return counted, changes, dates

    def links(self, edits, reviews=()):
        counted, changes, dates = self.frames(edits)
        return coordination_links(counted, changes, dates, list(reviews), IDS)

    def test_same_file_within_30_days_links_both(self):
        links = self.links([("a", "m_0", "src/x.py", 0), ("b", "m_1", "src/x.py", 30)])
        assert links["m_0"] == {"m_1"} and links["m_1"] == {"m_0"} and links["m_2"] == set()

    def test_more_than_30_days_or_other_file_or_same_person_do_not_link(self):
        assert self.links([("a", "m_0", "src/x.py", 0), ("b", "m_1", "src/x.py", 31)])["m_0"] == set()
        assert self.links([("a", "m_0", "src/x.py", 0), ("b", "m_1", "src/y.py", 1)])["m_0"] == set()
        assert self.links([("a", "m_0", "src/x.py", 0), ("b", "m_0", "src/x.py", 1)])["m_0"] == set()

    def test_docs_and_generated_files_do_not_link(self):
        edits = [("a", "m_0", "README.md", 0), ("b", "m_1", "README.md", 1),
                 ("c", "m_0", "package-lock.json", 0), ("d", "m_1", "package-lock.json", 1)]
        assert self.links(edits)["m_0"] == set()

    def test_reviews_link_both_ways(self):
        links = self.links([], [rv(1, "m_2", "m_0")])
        assert links["m_2"] == {"m_0"} and links["m_0"] == {"m_2"}

    def test_points_are_weight_per_teammate(self):
        counted, changes, dates = self.frames([("a", "m_0", "src/x.py", 0), ("b", "m_1", "src/x.py", 2)])
        table, stamps = review_and_coordination([rv(1, "m_2", "m_0")], counted, changes, dates, IDS)
        assert table["coordination_points"].tolist() == [2 * COORD_WEIGHT, COORD_WEIGHT, COORD_WEIGHT]
        assert stamps == set()


def test_check_reviews_rejects_malformed_input():
    check_reviews([rv(1, "a", "b")])
    check_reviews([])
    for bad in ("x", [1], [{"pr": 1}], [rv("1", "a", "b")], [rv(1, "a", "b", comments=-1)],
                [rv(True, "a", "b")], [{**rv(1, "a", "b"), "state": None}]):
        with pytest.raises(ValueError):
            check_reviews(bad)


def test_score_members_with_reviews_facets_and_share():
    pts = pd.DataFrame({"code_points": [10.0, 0], "test_points": [0.0, 0], "doc_points": [0.0, 0],
                        "review_points": [0.0, 5.0], "coordination_points": [2.0, 2.0]}, index=["a", "b"])
    out = score_members_with_reviews(pts)
    assert out["share"].tolist() == [12 / 19, 7 / 19]
    assert out["review"].tolist() == [0.0, 1.0] and out["coordination"].tolist() == [0.5, 0.5]
    assert out["testing"].tolist() == [0.0, 0.0]


@pytest.fixture(scope="module")
def team(tmp_path_factory):
    sim = simulate(["steady", "heavy_lifter", "reviewer", "free_rider"], 5)
    repo = write_repo(sim, tmp_path_factory.mktemp("r") / "repo")
    return {"team_id": "t", "repo_path": str(repo), "members": members_for(sim), "reviews": reviews_for(sim)}


class TestInference:
    def test_without_reviews_nothing_changes(self, team):
        plain = analyze_repository({k: v for k, v in team.items() if k != "reviews"})
        assert plain["model_version"] == "lite-0.1"
        assert all(m["facets"]["review"] == 0.0 and m["facets"]["coordination"] == 0.0 for m in plain["members"])

    def test_with_reviews_version_facets_and_shares(self, team):
        result = analyze_repository(team)
        assert result["model_version"] == "lite-0.2"
        assert sum(m["share"] for m in result["members"]) == pytest.approx(1.0)
        review = [m["facets"]["review"] for m in result["members"]]
        assert sum(review) == pytest.approx(1.0) and review[2] == max(review)   # the 'reviewer' profile
        assert review[3] == 0.0                                                  # the free-rider reviews nobody
        coordination = [m["facets"]["coordination"] for m in result["members"]]
        assert sum(coordination) == pytest.approx(1.0)

    def test_reviews_move_the_share_towards_the_reviewer(self, team):
        plain = analyze_repository({k: v for k, v in team.items() if k != "reviews"})
        with_reviews = analyze_repository(team)
        assert with_reviews["members"][2]["share"] > plain["members"][2]["share"]

    def test_empty_review_list_still_uses_the_new_version(self, team):
        result = analyze_repository({**team, "reviews": []})
        assert result["model_version"] == "lite-0.2"
        assert all(m["facets"]["review"] == 0.0 for m in result["members"])

    def test_rubber_stamp_flag_is_shown_and_does_not_hide_credit(self, team):
        stamps = [rv(i, "m_3", "m_0", comments=0) for i in range(100, 104)]
        result = analyze_repository({**team, "reviews": stamps})
        assert "rubber_stamp_reviews" in result["members"][3]["flags"]
        assert result["members"][3]["facets"]["review"] == 1.0

    def test_bad_reviews_raise(self, team):
        with pytest.raises(ValueError, match="review"):
            analyze_repository({**team, "reviews": [{"pr": 1}]})
