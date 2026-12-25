"""Measured results on the model card."""
import json

import pytest

from fairshare_ml import model_card as mc


@pytest.fixture()
def results(tmp_path):
    (tmp_path / "gaming.csv").write_text('method,T1,All\nB7 FairShare-Lite,0.010,"0.050 [0.040, 0.060]"\nFairShare-Net,0.002,0.003\n')
    (tmp_path / "genuine.csv").write_text("method,Added: share change\nFairShare-Net,0.100\n")
    (tmp_path / "rows.csv").write_text("team,scorer\na,full\nb,full\n")
    return tmp_path


def test_numbers_are_copied_exactly(results):
    found = mc.read_results(results, "B7 FairShare-Lite")
    assert found["teams"] == 2 and found["tables"]["gaming"]["All"] == "0.050 [0.040, 0.060]"
    assert "genuine" not in found["tables"] and found["peer"] is None


def test_unknown_method_is_refused(results):
    with pytest.raises(ValueError, match="FairShare-Net"):
        mc.read_results(results, "nobody")


def test_card_shows_a_models_own_results(results, tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    info = {"kind": "net", "available": True, "model_version": "n", "model_dir": str(model)}
    assert "Measured results" not in mc.render_markdown(mc.build_model_card(info))  # nothing measured yet
    (model / "results.json").write_text(json.dumps(mc.read_results(results, "FairShare-Net")))
    text = mc.render_markdown(mc.build_model_card(info))
    assert "## Measured results" in text and "- All: 0.003" in text and "0.050" not in text
