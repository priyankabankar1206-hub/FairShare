import json
import random

import numpy as np
import pytest

from fairshare_ml.benchmark.reposim import simulate
from fairshare_ml.benchmark.sim_config import PROFILES
from fairshare_ml.graph.graph_builder import EDGE_TYPES, RepoGraph
from fairshare_ml.scoring.training_data import (
    COMMON, RISKY, build_corpus, build_example, injection_for_margin, load_example, random_profiles, truth_shares,
)

pytestmark = pytest.mark.slow
CONTAINS = EDGE_TYPES[4]


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    folder = tmp_path_factory.mktemp("corpus") / "c"
    build_corpus(folder, 3, seed=1, weeks=3, transforms=("T1", "T3", "T7", "T8"))
    return folder


def test_random_profiles_are_valid():
    rng = random.Random(0)
    for _ in range(50):
        profiles = random_profiles(rng)
        assert 3 <= len(profiles) <= 6 and all(p in PROFILES for p in profiles)
    assert set(COMMON + RISKY) <= set(PROFILES)


def test_injection_reaches_the_margin_when_possible():
    sim = simulate(["steady", "heavy_lifter", "reviewer"], 4, weeks=3)
    plus = injection_for_margin(sim, 2, 0.05, seed=1)
    assert truth_shares(plus)[2] - truth_shares(sim)[2] >= 0.05
    assert len(plus.commits) == len(sim.commits) + 3 and len(sim.pull_requests) == 0


class TestCorpus:
    def test_every_example_has_its_files(self, corpus):
        folders = sorted(corpus.glob("ex_*"))
        assert [f.name for f in folders] == ["ex_00000", "ex_00001", "ex_00002"]
        for folder in folders:
            meta = json.loads((folder / "meta.json").read_text())
            assert set(meta["transforms"]) | set(meta["skipped"]) == {"T1", "T3", "T7", "T8"}
            for name in ["base", "plus", *meta["transforms"]]:
                assert (folder / f"{name}.npz").exists()
            assert sum(meta["truth_base"]) == pytest.approx(1.0) and sum(meta["truth_plus"]) == pytest.approx(1.0)
            assert meta["truth_plus"][meta["person_plus"]] > meta["truth_base"][meta["person_plus"]]
            assert all(0 <= p < len(meta["profiles"]) for p in meta["transforms"].values())

    def test_the_removal_counterfactual(self, corpus):
        found = 0
        for folder in sorted(corpus.glob("ex_*")):
            example = load_example(folder)
            meta = example["meta"]
            if meta["person_minus"] is None:
                assert example["minus"] is None
                continue
            found += 1
            who = meta["person_minus"]
            assert meta["truth_base"][who] - meta["truth_minus"][who] >= meta["margin"]
            assert example["minus"].num_nodes("commit") < example["base"].num_nodes("commit")
            assert example["minus"].node_ids["developer"] == example["base"].node_ids["developer"]
        assert found >= 1

    def test_load_example(self, corpus):
        example = load_example(sorted(corpus.glob("ex_*"))[0])
        assert isinstance(example["base"], RepoGraph) and isinstance(example["plus"], RepoGraph)
        assert example["gamed"] and all(isinstance(g, RepoGraph) for g, _ in example["gamed"].values())
        assert example["base"].node_ids["developer"] == example["plus"].node_ids["developer"]
        assert example["plus"].num_nodes("commit") > example["base"].num_nodes("commit")

    def test_generated_files_leave_the_graph_unchanged_and_t1_keeps_the_pull_requests(self, corpus):
        for folder in corpus.glob("ex_*"):
            example = load_example(folder)
            base = example["base"]
            if "T7" in example["gamed"]:
                gamed = example["gamed"]["T7"][0]
                assert gamed.node_ids["commit"] == base.node_ids["commit"] and gamed.node_ids["code_unit"] == base.node_ids["code_unit"]
                assert np.array_equal(gamed.x["commit"], base.x["commit"])
            if "T1" in example["gamed"]:
                t1 = example["gamed"]["T1"][0]
                assert t1.num_nodes("commit") > base.num_nodes("commit")
                assert t1.num_edges(CONTAINS) == base.num_edges(CONTAINS)

    def test_building_again_keeps_finished_examples_and_repairs_broken_ones(self, corpus):
        first = corpus / "ex_00000" / "meta.json"
        stamp = first.stat().st_mtime_ns
        (corpus / "ex_00002" / "meta.json").unlink()
        folders = build_corpus(corpus, 3, seed=1, weeks=3, transforms=("T1", "T3", "T7", "T8"))
        assert len(folders) == 3 and first.stat().st_mtime_ns == stamp
        assert (corpus / "ex_00002" / "meta.json").exists()

    def test_build_example_refuses_an_existing_folder(self, corpus):
        with pytest.raises(FileExistsError):
            build_example(corpus / "ex_00000", ["steady", "reviewer", "tester"], 1, weeks=2)


@pytest.fixture(scope="module")
def trained(corpus, tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from fairshare_ml.scoring.training import TrainConfig, train
    out = tmp_path_factory.mktemp("models") / "net-test"
    lines = []
    result = train(corpus, out, TrainConfig(epochs=2, batch_size=2, model_version="net-test"), log=lines.append)
    return out, result, lines


class TestTraining:
    def test_files_and_history(self, trained):
        out, result, lines = trained
        assert (out / "model.pt").exists() and (out / "config.json").exists() and (out / "history.jsonl").exists()
        assert [r["epoch"] for r in result["history"]] == [1, 2] and len(lines) == 2
        assert (result["n_train"], result["n_val"]) == (2, 1)
        record = result["history"][-1]
        assert {"invariance", "sensitivity", "truth", "peer", "removal", "val_gsi", "val_gws", "val_gws_removal"} <= set(record)
        assert all(np.isfinite(v) for v in record.values())
        config = json.loads((out / "config.json").read_text())
        assert config["model_version"] == "net-test" and len(config["val_examples"]) == 1

    def test_saved_model_loads(self, trained, corpus):
        from fairshare_ml.scoring.net import load_model, score_graph
        out, _, _ = trained
        scores = score_graph(load_model(out), load_example(sorted(corpus.glob("ex_*"))[0])["base"])
        assert sum(scores["share"]) == pytest.approx(1.0, abs=1e-5)

    def test_never_overwrites_a_model(self, trained, corpus):
        from fairshare_ml.scoring.training import TrainConfig, train
        with pytest.raises(FileExistsError):
            train(corpus, trained[0], TrainConfig(epochs=1))

    def test_needs_at_least_two_examples(self, tmp_path):
        pytest.importorskip("torch")
        from fairshare_ml.scoring.training import train
        with pytest.raises(ValueError, match="at least 2"):
            train(tmp_path / "empty", tmp_path / "m")

    def test_same_seed_same_result(self, corpus, tmp_path):
        from fairshare_ml.scoring.training import TrainConfig, train
        runs = [train(corpus, tmp_path / f"m{i}", TrainConfig(epochs=2, batch_size=2, seed=3), log=lambda s: None)["history"]
                for i in range(2)]
        assert runs[0] == runs[1]

    def test_evaluate_and_loss_variants(self, corpus):
        from fairshare_ml.scoring.losses import LossWeights
        from fairshare_ml.scoring.net import FairShareNet
        from fairshare_ml.scoring.training import Example, TrainConfig, _loss_for, corpus_folders, evaluate
        examples = [Example(f) for f in corpus_folders(corpus)]
        model = FairShareNet().eval()
        result = evaluate(model, examples)
        assert set(result) == {"gsi", "gsi_by_transform", "gws", "gws_removal"} and result["gsi"] >= 0
        assert set(result["gsi_by_transform"]) <= {"T1", "T3", "T7", "T8"}
        assert evaluate(model, []) == {"gsi": 0.0, "gsi_by_transform": {}, "gws": 0.0, "gws_removal": 0.0}
        b9 = TrainConfig(weights=LossWeights(0, 0, 0, 1, 0))                     # baseline B9: truth only
        loss, parts = _loss_for(FairShareNet().train(), examples[0], b9)
        assert float(loss.detach()) == pytest.approx(parts["truth"], abs=1e-6)


class TestVariantsAndLog:
    def test_ablation_study_writes_models_table_and_log_and_can_resume(self, corpus, tmp_path):
        pytest.importorskip("torch")
        pytest.importorskip("torch_geometric")
        from fairshare_ml.scoring.ablations import run_ablations
        from fairshare_ml.scoring.experiments import read_log
        from fairshare_ml.scoring.net import GraphSAGEBaseline, load_model
        from fairshare_ml.scoring.training import TrainConfig

        log = tmp_path / "log.jsonl"
        base = TrainConfig(epochs=1, batch_size=2)
        table = run_ablations(corpus, tmp_path / "abl", names=["full", "sage", "no_reach"], seeds=(0, 1), base=base,
                              experiment_log=log, log=lambda s: None)
        assert list(table.index) == ["full", "sage", "no_reach"] and (table["runs"] == 2).all()
        assert {"val_gsi_mean", "val_gws_mean", "val_gws_removal_mean", "truth_mean"} <= set(table.columns)
        assert (tmp_path / "abl" / "ablations.csv").exists() and (tmp_path / "abl" / "sage" / "seed1" / "model.pt").exists()
        assert isinstance(load_model(tmp_path / "abl" / "sage" / "seed0"), GraphSAGEBaseline)

        records = read_log(log)
        assert [r["name"] for r in records] == ["full", "full", "sage", "sage", "no_reach", "no_reach"]
        assert [r["seed"] for r in records] == [0, 1] * 3 and records[2]["config"]["model"] == "sage"
        assert records[4]["config"]["mask"]["drop_edges"] == [["code_unit", "depends_on", "code_unit"]]
        assert records[0]["corpus"]["n_examples"] == 3 and "val_gws_removal" in records[0]["metrics"]

        again = run_ablations(corpus, tmp_path / "abl", names=["full", "sage", "no_reach"], seeds=(0, 1), base=base,
                              experiment_log=log, log=lambda s: None)
        assert len(read_log(log)) == 6                       # nothing trained twice
        assert again.round(8).equals(table.round(8))

    def test_masked_training_uses_the_mask(self, corpus):
        pytest.importorskip("torch")
        pytest.importorskip("torch_geometric")
        from fairshare_ml.scoring.ablations import ABLATIONS
        from fairshare_ml.scoring.training import Example, corpus_folders
        folder = corpus_folders(corpus)[0]
        plain, masked = Example(folder), Example(folder, ABLATIONS["no_survival"].mask)
        names = plain.base["commit"].x_names
        column = names.index("survival")
        assert plain.base["commit"].x[:, column].max() > 0 and (masked.base["commit"].x[:, column] == 0).all()
        assert all((g["commit"].x[:, column] == 0).all() for g, _ in masked.gamed.values()) and (masked.plus["commit"].x[:, column] == 0).all()
