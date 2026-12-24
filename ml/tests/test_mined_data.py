"""Training examples from real histories (a small simulated repository stands in for a mined one)."""
import json

import pytest

from fairshare_ml.benchmark.reposim import simulate, write_repo
from fairshare_ml.scoring.mined_data import build_mined_corpus, build_mined_example, select_repositories
from fairshare_ml.scoring.training_data import build_corpus, load_example

TRANSFORMS = ("T1", "T6", "T7")


def row(i, name, commits=100, merges=0):
    return {"id": str(i), "full_name": name, "licence": "mit", "head_sha": "abc", "contributors": "3",
            "size_kb": "1", "stars": "0", "supported_files": "1", "top_share": "0.5",
            "commit_count": str(commits), "merge_commits": str(merges)}


def test_select_keeps_linear_and_small_repositories():
    rows = [row(1, "a/ok"), row(2, "a/merges", merges=6), row(3, "a/big", commits=5000), row(4, "a/edge", merges=5)]
    assert [r["full_name"] for r in select_repositories(rows)] == ["a/ok", "a/edge"]


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    sim = simulate(["steady", "heavy_lifter", "tester"], 3, weeks=3)
    return write_repo(sim, tmp_path_factory.mktemp("real") / "repo")


@pytest.mark.slow
class TestMinedExample:
    def test_has_gamed_copies_but_no_truth(self, repo, tmp_path):
        build_mined_example(repo, tmp_path / "ex", seed=1, transforms=TRANSFORMS)
        example = load_example(tmp_path / "ex")
        assert example["plus"] is None and example["minus"] is None
        assert example["gamed"] and "truth_base" not in example["meta"]
        assert example["base"].node_ids["developer"][0] == "m_0"
        assert "sim.test" not in (tmp_path / "ex" / "meta.json").read_text()

    def test_broken_repository_is_reported_and_skipped(self, repo, tmp_path):
        table = tmp_path / "repos"
        table.mkdir()
        rows = [row(1, "a/good"), row(2, "a/empty")]
        (table / "corpus_repos.csv").write_text(
            ",".join(rows[0]) + "\n" + "".join(",".join(r.values()) + "\n" for r in rows))
        clones = tmp_path / "clones"
        clones.mkdir()
        repo_copy = clones / "a__good"
        import shutil
        shutil.copytree(repo, repo_copy)
        write_repo(simulate(["steady"], 1, weeks=1), clones / "a__empty")  # one member only
        built = build_mined_corpus(table, clones, tmp_path / "out", transforms=TRANSFORMS, log=lambda s: None)
        assert [f.name for f in built] == ["ex_00001"]
        assert "a/empty" in (tmp_path / "out" / "failures.txt").read_text()

    def test_training_uses_both_kinds(self, repo, tmp_path):
        torch = pytest.importorskip("torch")  # noqa: F841
        pytest.importorskip("torch_geometric")
        from fairshare_ml.scoring.training import TrainConfig, train

        build_corpus(tmp_path / "sim", 3, seed=1, weeks=3, transforms=("T7",))
        for i in range(2):
            build_mined_example(repo, tmp_path / "mined" / f"ex_{i:05d}", seed=i, transforms=TRANSFORMS)
        result = train(tmp_path / "sim", tmp_path / "model", TrainConfig(epochs=2), log=lambda s: None,
                       mined_dir=tmp_path / "mined")
        assert result["n_train_mined"] == 1
        assert "val_gsi_mined" in result["history"][-1]
        saved = json.loads((tmp_path / "model" / "config.json").read_text())
        assert "mined" in json.dumps(saved)
