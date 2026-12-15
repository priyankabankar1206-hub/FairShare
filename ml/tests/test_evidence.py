import pandas as pd
import pytest

from fairshare_ml.benchmark.injection import inject_real_work
from fairshare_ml.benchmark.reposim import members_for, simulate, write_repo
from fairshare_ml.cleaning.extended import EXTENDED_COLUMNS
from fairshare_ml.explain.evidence import (
    commit_item, member_evidence, rank_commits, repository_evidence, review_item, review_sample,
)
from fairshare_ml.explain.verify import is_faithful


def row(**kw):
    base = {c: 0 for c in EXTENDED_COLUMNS}
    base.update(hash="3f2a9c1" + "0" * 33, author_email="a@x", flag="substantive", survival=0.0)
    base.update(kw)
    return pd.Series(base)


def frame(*rows):
    return pd.DataFrame(list(rows))


class TestSentences:
    def test_the_documented_example(self):
        item = commit_item(row(new_functions=3, code_lines=20, complexity_delta=9, survival=0.85, reach=4))
        assert item["text"] == ("Commit 3f2a9c1 added 3 functions, raised complexity by 9, "
                                "85% of its lines survive, and the files it changed are imported 4 times elsewhere.")
        assert item["facts"] == {"commit": "3f2a9c1", "new_functions": 3, "complexity_delta": 9,
                                 "survival_percent": 85, "reach": 4}

    def test_singular_forms_and_two_part_join(self):
        item = commit_item(row(new_functions=1, code_lines=4, survival=1.0))
        assert item["text"] == "Commit 3f2a9c1 added 1 function and 100% of its lines survive."

    def test_tests_docs_and_code_lines(self):
        item = commit_item(row(code_lines=2, new_test_functions=2, new_assertions=1, doc_lines=3, test_lines=9, survival=0.5))
        assert "added 2 code lines" in item["text"] and "added 2 tests with 1 assertion" in item["text"]
        assert "added 3 documentation lines" in item["text"] and "50% of its lines survive" in item["text"]

    def test_commit_with_nothing_to_say(self):
        assert commit_item(row())["text"] == "Commit 3f2a9c1 changed the code."

    def test_every_sentence_is_backed_by_its_facts(self):
        for r in (row(new_functions=2, complexity_delta=5, survival=0.3, reach=2, code_lines=9),
                  row(test_lines=4, survival=1.0), row()):
            item = commit_item(r)
            assert is_faithful(item["text"], " ".join(str(v) for v in item["facts"].values()))

    def test_review_sentence(self):
        item = review_item({"pr": 12, "comments": 1, "state": "approved"})
        assert item["text"] == "Reviewed pull request #12 (1 comment, approved)."


class TestRanking:
    def rows(self):
        return frame(
            row(hash="a" * 40, code_lines=10, survival=1.0, surviving_code=10),
            row(hash="b" * 40, code_lines=30, survival=1.0, surviving_code=30),
            row(hash="c" * 40),
        )

    def test_lite_points_by_default(self):
        ranked = rank_commits(self.rows())
        assert [h[0] for h in ranked["hash"]] == ["b", "a"]  # the empty commit earns nothing

    def test_model_importance_overrides(self):
        ranked = rank_commits(self.rows(), {"a" * 40: 0.9, "c" * 40: 0.2})
        assert [h[0] for h in ranked["hash"]] == ["a", "c"]

    def test_empty_input(self):
        assert rank_commits(frame(row()).iloc[0:0]).empty


class TestMemberEvidence:
    def rows(self, n=8):
        return frame(*[row(hash=f"{i:040x}", code_lines=i + 1, surviving_code=i + 1, survival=1.0) for i in range(n)])

    def test_top_five_in_order_with_ranks(self):
        ev = member_evidence("m_1", self.rows())
        assert [i["rank"] for i in ev["items"]] == [1, 2, 3, 4, 5]
        assert ev["items"][0]["importance"] >= ev["items"][1]["importance"]
        assert ev["score_source"] == "lite_points"
        assert all(i["text_source"] == "template" for i in ev["items"])
        assert len(member_evidence("m_1", self.rows(), max_items=2)["items"]) == 2
        assert len(member_evidence("m_1", self.rows(2))["items"]) == 2

    def test_reviews_only_with_importance(self):
        reviews = [{"pr": 4, "comments": 3, "state": "approved", "author": "m_2", "importance": 0.0},
                   {"pr": 5, "comments": 1, "state": "commented", "author": "m_2", "importance": 1e9}]
        ev = member_evidence("m_1", self.rows(3), reviews=reviews)
        assert ev["items"][0]["type"] == "review" and ev["items"][0]["pr"] == 5
        assert all(i["pr"] != 4 for i in ev["items"] if i["type"] == "review")
        edge_types = {e["type"] for e in ev["subgraph"]["edges"]}
        assert {"reviewed", "opened", "authored"} <= edge_types

    def test_subgraph_files_and_dependencies_without_generated_files(self):
        rows = frame(row(hash="a" * 40, code_lines=5, surviving_code=5, survival=1.0))
        changes = pd.DataFrame({"hash": ["a" * 40] * 3, "path": ["src/a.py", "src/b.py", "package-lock.json"]})
        ev = member_evidence("m_1", rows, changes, {"src/a.py": {"src/b.py"}, "src/b.py": set()})
        ids = {n["id"] for n in ev["subgraph"]["nodes"]}
        assert {"dev:m_1", "commit:aaaaaaa", "file:src/a.py", "file:src/b.py"} == ids
        assert {"source": "file:src/a.py", "target": "file:src/b.py", "type": "depends_on"} in ev["subgraph"]["edges"]

    def test_reword_is_checked(self):
        ok = member_evidence("m", self.rows(1), reword=lambda s: s.replace("added", "wrote"))
        assert ok["items"][0]["text_source"] == "reworded"
        bad = member_evidence("m", self.rows(1), reword=lambda s: s + " It fixed 40 bugs.")
        assert bad["items"][0]["text_source"] == "template" and "40" not in bad["items"][0]["text"]

    def test_model_importance_changes_source_and_order(self):
        ev = member_evidence("m", self.rows(3), importance={f"{0:040x}": 5.0})
        assert ev["score_source"] == "model" and len(ev["items"]) == 1


@pytest.fixture(scope="module")
def evidence(tmp_path_factory):
    sim = inject_real_work(simulate(["steady", "heavy_lifter", "reviewer", "free_rider"], 5), 3)
    repo = write_repo(sim, tmp_path_factory.mktemp("e") / "r")
    request = {"team_id": "t", "repo_path": str(repo), "members": members_for(sim)}
    return repository_evidence(request)


class TestRepository:
    def test_members_in_request_order_and_all_sentences_faithful(self, evidence):
        assert list(evidence) == ["m_0", "m_1", "m_2", "m_3"]
        for e in evidence.values():
            assert 0 < len(e["items"]) <= 5
            for item in e["items"]:
                assert is_faithful(item["text"], " ".join(str(v) for v in item["facts"].values()))

    def test_the_injected_work_is_the_top_evidence_with_its_reach(self, evidence):
        top = evidence["m_3"]["items"][0]
        assert "imported 2 times elsewhere" in top["text"] and top["facts"]["reach"] == 2
        files = [n["id"] for n in evidence["m_3"]["subgraph"]["nodes"] if n["type"] == "file"]
        assert "file:src/mod_5.py" in files

    def test_sample_for_human_reading(self, evidence):
        sample = review_sample(evidence, n=6, seed=1)
        assert len(sample) == 6 and sample == review_sample(evidence, n=6, seed=1)
        assert len(review_sample(evidence, n=500)) == sum(len(e["items"]) for e in evidence.values())

    def test_bad_requests_and_empty_repository(self, tmp_path):
        with pytest.raises(ValueError):
            repository_evidence({"team_id": "t"})
        from tests.helpers import init_repo
        repo = init_repo(tmp_path / "empty")
        out = repository_evidence({"team_id": "t", "repo_path": str(repo), "members": [{"member_id": "m", "emails": []}]})
        assert out["m"]["items"] == []

    def test_unmapped_authors_are_ignored(self, tmp_path):
        sim = simulate(["steady", "heavy_lifter"], 2, weeks=2)
        repo = write_repo(sim, tmp_path / "r")
        only_first = repository_evidence({"team_id": "t", "repo_path": str(repo), "members": members_for(sim)[:1]})
        assert list(only_first) == ["m_0"] and only_first["m_0"]["items"]
