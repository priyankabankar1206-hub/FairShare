"""Paper tables (run_benchmark.py)."""
import json

import pandas as pd
import pytest

from fairshare_ml.scoring import evaluation as ev
from fairshare_ml.scoring import paper_tables as pt


def rows(scorers):
    meta = {"transforms": {"T1": 0, "T7": 1}, "person_plus": 0, "person_minus": 1, "margin": 0.05}
    shares = {"base": [0.5, 0.5], "T1": [0.6, 0.4], "T7": [0.5, 0.5], "plus": [0.6, 0.4], "minus": [0.6, 0.4]}
    found = [r for team in ("a", "b", "c") for s in scorers for r in ev.measure(team, s, shares, meta)]
    return pd.DataFrame(found, columns=ev.COLUMNS)


def test_study_models(tmp_path):
    for name in ("full/seed0", "full/seed1", "sage/seed0"):
        (tmp_path / name).mkdir(parents=True)
        (tmp_path / name / "model.pt").write_bytes(b"")
    found = pt.study_models(tmp_path)
    assert {k: len(v) for k, v in found.items()} == {"full": 2, "sage": 1}


def test_tables_and_markdown():
    tables = pt.build_tables(rows(["b1", "b7", "full", "no_week"]), 50)
    assert set(tables) == {"gaming", "genuine", "differences", "ablations", "ablation_differences"}
    title, table = tables["gaming"]
    assert len(table) == 3  # no_week is only in the ablation tables
    text = pt.to_markdown(title, table)
    assert text.startswith(f"## {title}") and "FairShare-Net" in text


def test_no_teacher_model_means_no_ablations():
    assert "ablations" not in pt.build_tables(rows(["b1", "b7"]), 50)


def test_unseen_folders_excludes_training_seeds(tmp_path):
    for corpus, seeds in (("train", [1, 2]), ("test", [1, 9])):
        for i, seed in enumerate(seeds):
            folder = tmp_path / corpus / f"ex_{i:05d}"
            folder.mkdir(parents=True)
            (folder / "meta.json").write_text(json.dumps({"seed": seed}))
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"corpus": str(tmp_path / "train"), "val_examples": ["ex_00001"]}))
    test_folders = sorted((tmp_path / "test").iterdir())
    assert pt.unseen_folders(test_folders, tmp_path / "test", model) == {test_folders[1]}


@pytest.mark.slow
def test_collect_baselines(tmp_path):
    from fairshare_ml.scoring.training_data import build_corpus
    build_corpus(tmp_path / "c", 2, seed=5, weeks=3, transforms=("T7",))
    found = pt.collect(tmp_path / "c", {}, True, log=lambda s: None)
    assert found["team"].nunique() == 2 and {"b1", "b7"} <= set(found["scorer"])
