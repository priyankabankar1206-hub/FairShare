import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from fairshare_ml.benchmark.reposim import members_for, simulate, write_repo
from fairshare_ml.benchmark.reviews import pull_requests_for, reviews_for
from fairshare_ml.graph.graph_builder import build_graph
from fairshare_ml.scoring.losses import (
    LossWeights, invariance_loss, kl_divergence, normalise, peer_loss, removal_loss, sensitivity_loss, total_loss,
)
from fairshare_ml.scoring.net import (
    FACETS, MODEL_EDGE_TYPES, FairShareNet, NetConfig, load_model, save_model, score_graph, with_reverse_edges,
)
from tests.helpers import init_repo


def request_for(sim, repo):
    return {"team_id": "t", "repo_path": str(repo), "members": members_for(sim),
            "reviews": reviews_for(sim), "pull_requests": pull_requests_for(sim, str(repo))}


@pytest.fixture(scope="module")
def request_(tmp_path_factory):
    sim = simulate(["steady", "heavy_lifter", "reviewer", "free_rider"], 5, weeks=3)
    return request_for(sim, write_repo(sim, tmp_path_factory.mktemp("net") / "repo"))


@pytest.fixture(scope="module")
def graph(request_):
    return build_graph(request_)


@pytest.fixture()
def model():
    torch.manual_seed(0)
    return FairShareNet().eval()


class TestEdges:
    def test_reverse_edges(self):
        assert ("commit", "rev_authored", "developer") in MODEL_EDGE_TYPES
        assert ("code_unit", "rev_depends_on", "code_unit") in MODEL_EDGE_TYPES
        assert ("developer", "rev_coedits", "developer") not in MODEL_EDGE_TYPES  # already both ways
        assert len(with_reverse_edges([("a", "x", "b")])) == 2


class TestForward:
    def test_outputs(self, model, graph):
        out = model(graph.to_heterodata())
        d = graph.num_nodes("developer")
        assert out["share"].shape == (d,) and out["raw"].shape == (d,) and out["embedding"].shape == (d, 64)
        assert out["facets"].shape == (d, len(FACETS)) == out["facet_share"].shape
        assert float(out["share"].sum().detach()) == pytest.approx(1.0, abs=1e-5) and (out["share"] > 0).all()
        assert (out["facets"] >= 0).all()
        assert out["facet_share"].sum(dim=0).tolist() == pytest.approx([1.0] * len(FACETS), abs=1e-4)

    def test_facet_weights_start_at_one_and_stay_positive(self, model):
        assert torch.nn.functional.softplus(model.facet_weight).tolist() == pytest.approx([1.0] * 5, abs=1e-5)

    def test_same_input_same_output_in_eval_mode(self, model, graph):
        data = graph.to_heterodata()
        assert torch.equal(model(data)["share"], model(data)["share"])

    def test_dropout_only_acts_in_training_mode(self, graph):
        model = FairShareNet(NetConfig(dropout=0.5))
        data = graph.to_heterodata()
        model.train()
        assert not torch.equal(model(data)["share"], model(data)["share"])
        model.eval()
        assert torch.equal(model(data)["share"], model(data)["share"])

    def test_renaming_people_only_reorders_the_output(self, model, request_, graph):
        swapped = copy.deepcopy(request_)
        swapped["members"] = [request_["members"][1], request_["members"][0], *request_["members"][2:]]   # same people, new order
        a, b = model(graph.to_heterodata())["share"], model(build_graph(swapped).to_heterodata())["share"]
        assert b.tolist() == pytest.approx(a[[1, 0, 2, 3]].tolist(), abs=1e-5)

    def test_team_of_one_has_share_exactly_one(self, model, tmp_path):
        sim = simulate(["steady"], 3, weeks=2)
        g = build_graph(request_for(sim, write_repo(sim, tmp_path / "r")))
        assert model(g.to_heterodata())["share"].tolist() == [1.0]

    def test_repository_without_commits(self, model, tmp_path):
        repo = init_repo(tmp_path / "e")
        req = {"team_id": "t", "repo_path": str(repo),
               "members": [{"member_id": "a", "emails": ["a@x.y"]}, {"member_id": "b", "emails": ["b@x.y"]}]}
        assert model(build_graph(req).to_heterodata())["share"].tolist() == pytest.approx([0.5, 0.5])

    def test_no_developers(self, model, tmp_path):
        repo = init_repo(tmp_path / "n")
        data = build_graph({"team_id": "t", "repo_path": str(repo),
                            "members": [{"member_id": "a", "emails": ["a@x.y"]}]}).to_heterodata()
        data["developer"].x, data["developer"].week = data["developer"].x[:0], data["developer"].week[:0]
        out = model(data)
        assert out["share"].shape == (0,) and out["facets"].shape == (0, 5) and out["facet_share"].shape == (0, 5)

    def test_week_numbers_beyond_the_table_are_clamped(self, model, graph):
        data = graph.to_heterodata()
        data["commit"].week = data["commit"].week + 10_000
        assert torch.isfinite(model(data)["share"]).all()

    def test_commit_vectors_are_used_when_configured(self, request_, graph):
        shas = graph.node_ids["commit"]
        with_vectors = build_graph(request_, embeddings={h: np.arange(4.0) for h in shas})
        model = FairShareNet(NetConfig(semantic_dim=4)).eval()
        assert model(with_vectors.to_heterodata())["share"].shape == (4,)
        with pytest.raises(ValueError, match="expects 4"):
            model(graph.to_heterodata())

    def test_gradients_reach_the_important_parts(self, graph):
        model = FairShareNet().train()
        out = model(graph.to_heterodata())
        out["share"][0].backward()
        for name, parameter in model.named_parameters():
            if name.startswith(("facet_weight", "input.developer", "input.commit", "facet_heads.0")):
                assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in model.named_parameters() if n.startswith("convs"))


class TestSaving:
    def test_round_trip_and_no_overwrite(self, model, graph, tmp_path):
        save_model(model, tmp_path / "v1", {"model_version": "net-test"})
        loaded = load_model(tmp_path / "v1")
        assert score_graph(loaded, graph) == score_graph(model, graph)
        with pytest.raises(FileExistsError):
            save_model(model, tmp_path / "v1")

    def test_score_graph(self, model, graph):
        out = score_graph(model, graph)
        assert out["member_ids"] == ["m_0", "m_1", "m_2", "m_3"] and sum(out["share"]) == pytest.approx(1.0, abs=1e-5)
        assert list(out["facets"]) == list(FACETS) and all(len(v) == 4 for v in out["facet_share"].values())

    def test_config_is_restored(self, tmp_path, graph):
        model = FairShareNet(NetConfig(hidden=32, heads=2, layers=1, facet_hidden=8)).eval()
        save_model(model, tmp_path / "small")
        assert load_model(tmp_path / "small").config == model.config


class TestLosses:
    P = torch.tensor([0.5, 0.3, 0.2])

    def test_kl(self):
        assert float(kl_divergence(self.P, self.P)) == pytest.approx(0.0, abs=1e-6)
        q = torch.tensor([0.2, 0.3, 0.5])
        assert float(kl_divergence(self.P, q)) > 0
        assert float(kl_divergence(self.P, q)) == pytest.approx(float(kl_divergence(q, self.P)), abs=1e-6)  # symmetric here
        assert float(kl_divergence(self.P, torch.tensor([0.9, 0.05, 0.05]))) != float(kl_divergence(torch.tensor([0.9, 0.05, 0.05]), self.P))

    def test_invariance(self):
        assert float(invariance_loss(self.P, [self.P, self.P])) == pytest.approx(0.0, abs=1e-6)
        assert float(invariance_loss(self.P, [])) == 0.0
        other = torch.tensor([0.2, 0.3, 0.5])
        assert float(invariance_loss(self.P, [self.P, other])) == pytest.approx(float(kl_divergence(self.P, other)) / 2, abs=1e-6)

    @pytest.mark.parametrize("rise, expected", [(0.10, 0.0), (0.05, 0.0), (0.02, 0.03), (0.0, 0.05), (-0.04, 0.09)])
    def test_sensitivity(self, rise, expected):
        base = torch.tensor([0.4, 0.6])
        plus = torch.tensor([0.4 + rise, 0.6 - rise])
        assert float(sensitivity_loss(base, plus, 0, 0.05)) == pytest.approx(expected, abs=1e-6)

    @pytest.mark.parametrize("fall, expected", [(0.10, 0.0), (0.05, 0.0), (0.02, 0.03), (0.0, 0.05), (-0.04, 0.09)])
    def test_removal_is_the_mirror_of_sensitivity(self, fall, expected):
        base = torch.tensor([0.6, 0.4])
        minus = torch.tensor([0.6 - fall, 0.4 + fall])
        assert float(removal_loss(base, minus, 0, 0.05)) == pytest.approx(expected, abs=1e-6)

    def test_removal_enters_the_total_with_its_weight(self):
        base = torch.tensor([0.5, 0.5], requires_grad=True)
        minus = torch.tensor([0.5, 0.5])
        loss, parts = total_loss(base, [], None, None, LossWeights(0, 0, 0, 0, removal=4.0), margin=0.05, minus=minus, person_minus=1)
        assert parts["removal"] == pytest.approx(0.05) and float(loss.detach()) == pytest.approx(0.2, abs=1e-6)
        loss.backward()
        assert base.grad[1] < 0                      # raising the share of the person who lost work lowers the loss

    def test_peer_and_truth_targets_are_rescaled(self):
        assert float(peer_loss(self.P, self.P * 7)) == pytest.approx(0.0, abs=1e-6)
        assert normalise(torch.tensor([2.0, 2.0, -1.0])).tolist() == [0.5, 0.5, 0.0]

    def test_total_loss_weights_and_missing_parts(self):
        base = torch.tensor([0.5, 0.5], requires_grad=True)
        gamed, plus = [torch.tensor([0.9, 0.1])], torch.tensor([0.5, 0.5])
        loss, parts = total_loss(base, gamed, plus, 0, LossWeights(invariance=2.0, sensitivity=3.0), margin=0.05)
        assert parts["invariance"] > 0 and parts["sensitivity"] == pytest.approx(0.05) and parts["truth"] == parts["peer"] == 0.0
        assert float(loss.detach()) == pytest.approx(2.0 * parts["invariance"] + 3.0 * 0.05, abs=1e-5)
        loss.backward()
        assert base.grad is not None
        none, parts = total_loss(base.detach(), [], None, None, LossWeights())
        assert float(none) == 0.0 and set(parts) == {"invariance", "sensitivity", "truth", "peer", "removal"}

    def test_truth_and_peer_enter_with_their_weights(self):
        base = torch.tensor([0.5, 0.5])
        loss, parts = total_loss(base, [], None, None, LossWeights(0, 0, peer=0.5, truth=2.0),
                                 truth=torch.tensor([0.9, 0.1]), peer=torch.tensor([0.1, 0.9]))
        assert float(loss) == pytest.approx(2.0 * parts["truth"] + 0.5 * parts["peer"], abs=1e-5)
