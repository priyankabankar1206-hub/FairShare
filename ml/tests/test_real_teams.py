"""Rated real teams, fine-tuning and the evidence check (a simulated team stands in for a real one)."""
import json

import pytest

from fairshare_ml.benchmark.reposim import members_for, simulate, write_repo
from fairshare_ml.scoring import real_teams as rt


def csv_file(tmp_path, text):
    path = tmp_path / "r.csv"
    path.write_text(text, encoding="utf-8-sig")
    return path


def test_ratings_ignore_self_ratings(tmp_path):
    path = csv_file(tmp_path, "rater,ratee,score\na,a,5\na,b,2\nb,a,4\nc,a,2\nc,c,5\na,c,1\n")
    assert rt.read_ratings(path, ["a", "b", "c"]) == {"a": 3, "b": 2, "c": 1}


@pytest.mark.parametrize("text,message", [
    ("name,points\na,1\n", "columns"), ("member_id,score\na,1\n", "no rating"),
    ("member_id,score\na,1\nz,1\n", "unknown member"), ("member_id,score\na,-1\nb,1\n", "0 or more")])
def test_bad_ratings_are_explained(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        rt.read_ratings(csv_file(tmp_path, text), ["a", "b"])


@pytest.mark.slow
def test_add_finetune_and_check_evidence(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from fairshare_ml import service
    from fairshare_ml.scoring.net import FairShareNet, save_model

    sim = simulate(["heavy_lifter", "steady", "tester"], 4, weeks=3)
    repo = str(write_repo(sim, tmp_path / "repo"))
    members = members_for(sim)
    ratings = csv_file(tmp_path, "member_id,score\n" + "".join(f"{m['member_id']},{i + 1}\n" for i, m in enumerate(members)))
    for name in ("t1", "t2", "t3"):
        rt.make_rated_team({"team_id": name, "repo_path": repo, "members": members}, ratings, tmp_path / "teams")
    assert "sim.test" not in (tmp_path / "teams" / "t1" / "peer.json").read_text()

    torch.manual_seed(0)
    save_model(FairShareNet(), tmp_path / "base", {"model_version": "base"})
    assert rt.finetune_and_save(tmp_path / "base", tmp_path / "teams", tmp_path / "tuned", epochs=1) == 3
    card = service.model_card(tmp_path / "tuned")
    assert card["training"]["real_teams_for_fine_tuning"] == 3 and card["model_version"] == "tuned"

    from fairshare_ml.scoring.training_data import build_corpus
    build_corpus(tmp_path / "corpus", 1, seed=3, weeks=3, transforms=("T7",))
    rows = rt.check_evidence(tmp_path / "base", tmp_path / "corpus", k=2, log=lambda s: None)
    summary = rt.evidence_summary(rows, 50)
    assert set(summary["method"]) == {"attention", "explainer"}
