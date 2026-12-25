"""Evidence ranked by a FairShare-Net model (untrained here: the mechanics are tested, not the quality)."""
import pytest

pytest.importorskip("torch_geometric")
import torch  # noqa: E402

from fairshare_ml import service  # noqa: E402
from fairshare_ml.benchmark.reposim import members_for, simulate, write_repo  # noqa: E402
from fairshare_ml.explain.model_importance import fidelity, model_importance  # noqa: E402
from fairshare_ml.graph.graph_builder import build_graph  # noqa: E402
from fairshare_ml.scoring.net import FairShareNet, GraphSAGEBaseline, save_model  # noqa: E402

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    sim = simulate(["heavy_lifter", "steady", "tester"], 4, weeks=3)
    folder = tmp_path_factory.mktemp("evidence")
    request = {"team_id": "t", "repo_path": str(write_repo(sim, folder / "repo")), "members": members_for(sim)}
    ids = [m["member_id"] for m in request["members"]]
    request["pull_requests"] = [{"number": 1, "author": ids[0], "opened_at": "2026-01-10T10:00:00+00:00"}]
    request["reviews"] = [{"pr": 1, "reviewer": ids[1], "author": ids[0], "comments": 3, "state": "approved"}]
    torch.manual_seed(0)
    model = FairShareNet().eval()
    save_model(model, folder / "model", {"model_version": "test"})
    return request, build_graph(request), model, folder / "model", ids


@pytest.mark.parametrize("method", ["attention", "explainer"])
def test_importance_covers_only_the_members_own_items(setup, method):
    request, graph, model, _, ids = setup
    found = model_importance(model, graph, ids[1], method, steps=10)
    data = graph.to_heterodata()
    own = data["developer", "authored", "commit"].edge_index
    mine = {graph.node_ids["commit"][c] for d, c in own.t().tolist() if d == 1}
    assert {k for k in found if not k.startswith("pr:")} == mine
    assert "pr:1" in found and all(0 < v <= 1 for v in found.values())
    assert found == model_importance(model, graph, ids[1], method, steps=10)  # repeatable


def test_shares_are_unchanged_afterwards(setup):
    _, graph, model, _, ids = setup
    data = graph.to_heterodata()
    before = model(data)["share"].detach()
    importance = model_importance(model, graph, ids[0], "explainer", steps=5)
    result = fidelity(model, graph, ids[0], importance, k=3, draws=5)
    assert result["items"] == len(importance) and result["top"] >= 0 and result["random"] >= 0
    assert torch.equal(model(data)["share"].detach(), before)  # no hook left behind
    assert all(p.grad is None for p in model.parameters())


def test_bad_arguments(setup):
    _, graph, model, _, ids = setup
    for bad in (dict(member_id="nobody"), dict(member_id=ids[0], method="magic")):
        with pytest.raises(ValueError):
            model_importance(model, graph, **bad)
    with pytest.raises(ValueError):
        model_importance(GraphSAGEBaseline(), graph, ids[0])


def test_service_uses_the_model_and_falls_back(setup, tmp_path, monkeypatch):
    request, _, _, model_dir, ids = setup
    monkeypatch.delenv("FAIRSHARE_MODEL_DIR", raising=False)
    result = service.evidence_for(request, ids[1], model_dir=model_dir, max_items=50, strict=True)
    assert result["score_source"] == "model" and result["method"] == "attention"
    review = [i for i in result["items"] if i["type"] == "review"]
    assert review and review[0]["text"] == "Reviewed pull request #1 (3 comments, approved)."
    assert service.evidence_for(request, ids[1])["score_source"] == "lite_points"
    assert service.evidence_for(request, ids[1], model_dir=tmp_path)["score_source"] == "lite_points"
    with pytest.raises(Exception):
        service.evidence_for(request, ids[1], model_dir=tmp_path, strict=True)
