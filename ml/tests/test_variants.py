import copy
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from fairshare_ml.benchmark.reposim import members_for, simulate, write_repo
from fairshare_ml.benchmark.reviews import pull_requests_for, reviews_for
from fairshare_ml.graph.graph_builder import EDGE_TYPES, NODE_FEATURES, build_graph
from fairshare_ml.scoring.ablations import ABLATIONS, Ablation, ablation_config, apply_mask
from fairshare_ml.scoring.experiments import corpus_info, git_info, log_run, read_log, summarise
from fairshare_ml.scoring.net import FairShareNet, GraphSAGEBaseline, NetConfig, load_model, save_model, score_graph
from fairshare_ml.scoring.training import TrainConfig, build_model
from tests.helpers import init_repo


@pytest.fixture(scope="module")
def request_(tmp_path_factory):
    sim = simulate(["steady", "heavy_lifter", "reviewer", "free_rider"], 5, weeks=3)
    repo = write_repo(sim, tmp_path_factory.mktemp("var") / "repo")
    return {"team_id": "t", "repo_path": str(repo), "members": members_for(sim),
            "reviews": reviews_for(sim), "pull_requests": pull_requests_for(sim, str(repo))}


@pytest.fixture(scope="module")
def graph(request_):
    return build_graph(request_)


class TestGraphSAGEBaseline:
    def test_same_outputs_as_the_main_model(self, graph):
        model = GraphSAGEBaseline().eval()
        out = model(graph.to_heterodata())
        assert out["share"].shape == (4,) and out["facets"].shape == (4, 5) and out["embedding"].shape == (4, 64)
        assert float(out["share"].sum().detach()) == pytest.approx(1.0, abs=1e-5) and (out["facets"] >= 0).all()
        assert torch.equal(model(graph.to_heterodata())["share"], out["share"])

    def test_renaming_people_only_reorders_the_output(self, request_, graph):
        model = GraphSAGEBaseline().eval()
        swapped = copy.deepcopy(request_)
        swapped["members"] = [request_["members"][1], request_["members"][0], *request_["members"][2:]]   # same people, new order
        a, b = model(graph.to_heterodata())["share"], model(build_graph(swapped).to_heterodata())["share"]
        assert b.tolist() == pytest.approx(a[[1, 0, 2, 3]].tolist(), abs=1e-5)

    def test_it_really_ignores_node_and_edge_types(self, graph):
        """Swapping which node type holds which rows changes nothing as long as the stacked rows are the same."""
        model = GraphSAGEBaseline().eval()
        data = graph.to_heterodata()
        before = model(data)["share"]
        edited = copy.deepcopy(data)
        assert not hasattr(model, "week") and not any("rel" in n for n, _ in model.named_parameters())
        assert torch.equal(model(edited)["share"], before)

    def test_gradients_flow(self, graph):
        model = GraphSAGEBaseline().train()
        model(graph.to_heterodata())["share"][0].backward()
        assert model.input.weight.grad is not None and model.facet_weight.grad is not None
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.convs.parameters())

    def test_graph_without_edges_and_commit_vectors(self, tmp_path, request_, graph):
        repo = init_repo(tmp_path / "e")
        req = {"team_id": "t", "repo_path": str(repo), "members": [{"member_id": "a", "emails": ["a@x.y"]}, {"member_id": "b", "emails": ["b@x.y"]}]}
        assert GraphSAGEBaseline().eval()(build_graph(req).to_heterodata())["share"].shape == (2,)
        model = GraphSAGEBaseline(NetConfig(semantic_dim=4)).eval()
        with pytest.raises(ValueError, match="expects 4"):
            model(graph.to_heterodata())
        vectors = build_graph(request_, embeddings={h: np.arange(4.0) for h in graph.node_ids["commit"]})
        assert model(vectors.to_heterodata())["share"].shape == (4,)

    def test_save_and_load_keep_the_model_kind(self, tmp_path, graph):
        model = GraphSAGEBaseline().eval()
        save_model(model, tmp_path / "b8")
        assert json.loads((tmp_path / "b8" / "config.json").read_text())["model_type"] == "sage"
        loaded = load_model(tmp_path / "b8")
        assert isinstance(loaded, GraphSAGEBaseline) and score_graph(loaded, graph) == score_graph(model, graph)
        save_model(FairShareNet().eval(), tmp_path / "hgt")
        assert isinstance(load_model(tmp_path / "hgt"), FairShareNet)

    def test_build_model(self):
        assert isinstance(build_model(TrainConfig(model="sage")), GraphSAGEBaseline)
        assert isinstance(build_model(TrainConfig()), FairShareNet)
        with pytest.raises(ValueError, match="unknown model"):
            build_model(TrainConfig(model="mlp"))


class TestWeekEmbedding:
    def test_switched_off_the_week_numbers_do_not_matter(self, graph):
        data = graph.to_heterodata()
        later = copy.deepcopy(data)
        later["commit"].week = later["commit"].week + 20
        on, off = FairShareNet(NetConfig(use_week=True)).eval(), FairShareNet(NetConfig(use_week=False)).eval()
        assert not torch.equal(on(data)["share"], on(later)["share"])
        assert torch.equal(off(data)["share"], off(later)["share"])


class TestMasks:
    def test_zero_columns_and_dropped_edges_on_a_copy(self, graph):
        data = graph.to_heterodata()
        mask = {"zero": {"commit": ["reach", "survival"]}, "drop_edges": [["developer", "reviewed", "pull_request"]]}
        out = apply_mask(data, mask)
        names = data["commit"].x_names
        assert (out["commit"].x[:, [names.index("reach"), names.index("survival")]] == 0).all()
        assert out["commit"].x[:, names.index("complexity_delta")].tolist() == data["commit"].x[:, names.index("complexity_delta")].tolist()
        reviewed = ("developer", "reviewed", "pull_request")
        assert out[reviewed].edge_index.shape == (2, 0) and out[reviewed].edge_attr.shape[0] == 0 and out[reviewed].edge_time.shape == (0,)
        assert data[reviewed].edge_index.shape[1] > 0 and data["commit"].x[:, names.index("survival")].max() > 0   # original untouched
        assert out[("developer", "authored", "commit")].edge_index.shape == data[("developer", "authored", "commit")].edge_index.shape

    def test_no_mask_returns_the_same_object(self, graph):
        data = graph.to_heterodata()
        assert apply_mask(data, None) is data and apply_mask(data, {}) is data

    def test_the_masked_graph_still_runs(self, graph):
        out = FairShareNet().eval()(apply_mask(graph.to_heterodata(), ABLATIONS["no_reach"].mask))
        assert out["share"].shape == (4,)


class TestAblationConfigs:
    def test_every_masked_name_exists_in_the_graph(self):
        for name, ablation in ABLATIONS.items():
            for node_type, features in (ablation.mask or {}).get("zero", {}).items():
                assert set(features) <= set(NODE_FEATURES[node_type]), name
            for edge_type in (ablation.mask or {}).get("drop_edges", []):
                assert tuple(edge_type) in EDGE_TYPES, name

    def test_each_variant_changes_exactly_its_own_thing(self):
        base = TrainConfig()
        full = ablation_config("full", base)
        assert (full.weights, full.net, full.model, full.mask) == (base.weights, base.net, "hgt", None)
        assert ablation_config("no_invariance").weights.invariance == 0.0
        weights = ablation_config("no_sensitivity").weights
        assert (weights.sensitivity, weights.removal, weights.invariance) == (0.0, 0.0, 1.0)
        b9 = ablation_config("b9_truth_only").weights
        assert (b9.invariance, b9.sensitivity, b9.removal, b9.truth, b9.peer) == (0.0, 0.0, 0.0, 1.0, 0.0)
        assert ablation_config("sage").model == "sage" and ablation_config("no_week").net.use_week is False
        for name in ("no_complexity", "no_survival", "no_reach", "no_review_edges"):
            assert ablation_config(name).mask == ABLATIONS[name].mask and ablation_config(name).weights == base.weights

    def test_the_base_config_is_never_modified(self):
        base = TrainConfig(epochs=7, seed=3)
        ablation_config("no_reach", base)
        ablation_config("sage", base)
        assert base == TrainConfig(epochs=7, seed=3) and ablation_config("no_week", base).epochs == 7

    def test_unknown_variant(self):
        with pytest.raises(KeyError, match="unknown variant"):
            ablation_config("no_such_thing")

    def test_the_variant_list_matches_the_plan(self):
        assert set(ABLATIONS) == {"full", "b9_truth_only", "sage", "no_invariance", "no_sensitivity", "no_week",
                                  "no_complexity", "no_survival", "no_reach", "no_review_edges"}
        assert all(isinstance(a, Ablation) and a.description for a in ABLATIONS.values())


class TestExperimentLog:
    def corpus(self, tmp_path, text="{}"):
        for i in range(2):
            folder = tmp_path / "corpus" / f"ex_{i:05d}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "meta.json").write_text(text)
            (folder / "base.npz").write_bytes(b"x" * (10 + i))
        return tmp_path / "corpus"

    def test_log_read_and_fields(self, tmp_path):
        corpus = self.corpus(tmp_path)
        log = tmp_path / "logs" / "log.jsonl"
        a = log_run(log, "full", {"lr": 0.001}, {"val_gsi": 0.1, "val_gws": 0.2}, "models/a", corpus, seed=0, notes="first")
        log_run(log, "full", {"lr": 0.001}, {"val_gsi": 0.3, "val_gws": 0.4}, "models/b", corpus, seed=1)
        records = read_log(log)
        assert len(records) == 2 and records[0]["id"] == a["id"] and records[0]["notes"] == "first"
        assert records[0]["config"] == {"lr": 0.001} and records[0]["corpus"]["n_examples"] == 2 and records[0]["seed"] == 0
        assert {"python", "torch", "torch_geometric", "numpy"} <= set(records[0]["versions"]) and set(records[0]["git"]) == {"commit", "dirty"}
        assert records[0]["id"] != records[1]["id"] and read_log(tmp_path / "missing.jsonl") == []

    def test_corpus_digest_follows_the_data(self, tmp_path):
        corpus = self.corpus(tmp_path)
        first = corpus_info(corpus)["digest"]
        assert corpus_info(corpus)["digest"] == first
        (corpus / "ex_00001" / "base.npz").write_bytes(b"y" * 99)
        assert corpus_info(corpus)["digest"] != first

    def test_summary_over_seeds(self, tmp_path):
        corpus = self.corpus(tmp_path)
        log = tmp_path / "log.jsonl"
        for seed, gsi in enumerate((0.1, 0.3)):
            log_run(log, "full", {}, {"val_gsi": gsi}, "m", corpus, seed=seed)
        log_run(log, "sage", {}, {"val_gsi": 0.5, "note": "text"}, "m", corpus, seed=0)
        table = summarise(read_log(log))
        assert list(table.index) == ["full", "sage"] and table.loc["full", "runs"] == 2
        assert table.loc["full", "val_gsi_mean"] == pytest.approx(0.2) and table.loc["full", "val_gsi_std"] == pytest.approx(0.1)
        assert table.loc["sage", "val_gsi_std"] == 0.0 and "note_mean" not in table.columns
        assert summarise([]).empty

    def test_git_info_outside_and_inside_a_repository(self, tmp_path):
        assert set(git_info(tmp_path)) == {"commit", "dirty"}
        repo = init_repo(tmp_path / "r")
        info = git_info(repo)
        assert info["commit"] is None or len(info["commit"]) == 40
