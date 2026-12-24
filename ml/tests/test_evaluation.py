"""Evaluation tables, bootstrap intervals and leave-one-team-out."""
import json
import math

import numpy as np
import pytest

from fairshare_ml.scoring import evaluation as ev
from fairshare_ml.scoring.training_data import build_corpus


def test_bootstrap():
    mean, low, high = ev.bootstrap_ci([0.1, 0.2, 0.3, 0.4])
    assert mean == pytest.approx(0.25) and 0.1 <= low < mean < high <= 0.4
    assert ev.bootstrap_ci([0.1, 0.2, 0.3, 0.4]) == (mean, low, high)  # repeatable
    assert math.isnan(ev.bootstrap_ci([0.5])[1]) and math.isnan(ev.bootstrap_ci([])[0])


def test_measure_and_tables():
    meta = {"transforms": {"T1": 0}, "person_plus": 1, "person_minus": None, "margin": 0.05}
    shares = {"base": [0.5, 0.5], "T1": [0.7, 0.3], "plus": [0.4, 0.6]}
    rows = []
    for team in ("a", "b"):
        rows += ev.measure(team, "x", shares, meta) + ev.measure(team, "y", {**shares, "T1": [0.5, 0.5]}, meta)
    import pandas as pd
    rows = pd.DataFrame(rows, columns=ev.COLUMNS)
    gaming = ev.gaming_table(rows, 100).set_index(["scorer", "test"])
    assert gaming.loc[("x", "all"), "movement"] == pytest.approx(0.2)
    assert gaming.loc[("y", "T1"), "movement"] == 0
    assert ev.genuine_table(rows, 100)["met"].tolist() == [1.0, 1.0]
    diff = ev.paired_differences(rows, "y", 100).set_index("test")
    assert diff.loc["gaming", "difference"] == pytest.approx(0.2)


def test_held_out_uses_only_unseen_examples(tmp_path):
    folders = [tmp_path / "c" / f"ex_{i}" for i in range(3)]
    model = tmp_path / "m"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"corpus": str(tmp_path / "c"), "val_examples": ["ex_1"]}))
    assert ev.held_out(folders, tmp_path / "c", [model]) == [folders[1]]
    assert ev.held_out(folders, tmp_path / "other", [model]) == folders


@pytest.mark.slow
def test_baselines_report(tmp_path):
    build_corpus(tmp_path / "c", 2, seed=1, weeks=3, transforms=("T1", "T7"))
    rows = ev.evaluate_corpus(tmp_path / "c", baselines=True, log=lambda s: None)
    assert {"b1", "b7"} <= set(rows["scorer"]) and "plus" in set(rows["test"])
    again = ev.evaluate_corpus(tmp_path / "c", baselines=True, log=lambda s: None)  # from the cache
    assert rows.equals(again)
    report = ev.write_report(rows, tmp_path / "out", reference="b7", n_boot=100)
    assert "## gaming" in report.read_text()


@pytest.mark.slow
def test_model_and_leave_one_team_out(tmp_path):
    pytest.importorskip("torch_geometric")
    from fairshare_ml.scoring.net import load_model
    from fairshare_ml.scoring.training import TrainConfig, train

    build_corpus(tmp_path / "c", 3, seed=1, weeks=3, transforms=("T7",))
    train(tmp_path / "c", tmp_path / "m", TrainConfig(epochs=1), log=lambda s: None)
    rows = ev.evaluate_corpus(tmp_path / "c", {"net": tmp_path / "m"}, log=lambda s: None)
    assert rows["team"].nunique() == 1  # only the validation example

    for folder in sorted((tmp_path / "c").glob("ex_*")):
        team = tmp_path / "teams" / folder.name
        team.mkdir(parents=True)
        (team / "graph.npz").write_bytes((folder / "base.npz").read_bytes())
        members = ev.load_example(folder)["base"].node_ids["developer"]
        (team / "peer.json").write_text(json.dumps({m: i + 1 for i, m in enumerate(members)}))
    teams = ev.load_rated_teams(tmp_path / "teams")
    table = ev.leave_one_team_out(load_model(tmp_path / "m"), teams, epochs=2, log=lambda s: None)
    assert len(table) == 3 and np.isfinite(table["error_tuned"]).all()
    assert ev.loto_summary(table, 100)["scorer"].tolist() == ["tuned", "untuned", "equal"]
