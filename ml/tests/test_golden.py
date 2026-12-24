import json

import pytest

from fairshare_ml import golden
from fairshare_ml.contract import AnalyzeResponse

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    return golden.golden_results(tmp_path_factory.mktemp("golden"))


def test_the_five_golden_teams_still_score_as_expected(results):
    problems = golden.compare(results, golden.load_expected())
    assert problems == [], "golden scores moved; if intended run  python -m fairshare_ml.golden --update --reason '...':\n" + "\n".join(problems)


def test_every_golden_response_matches_the_contract(results):
    assert len(results) == 5
    for response in results.values():
        AnalyzeResponse.model_validate(response)


def test_the_history_explains_every_change():
    lines = (golden.GOLDEN_DIR / "history.jsonl").read_text().splitlines()
    assert lines and all(json.loads(l)["reason"].strip() for l in lines)


def test_golden_teams_make_sense(results):
    assert results["balanced_four"]["imbalance"]["label"] == "balanced"
    shares = [m["share"] for m in results["lifter_and_free_rider"]["members"]]
    assert shares[0] == max(shares) and shares[2] == min(shares)
    gamer = results["gamer_in_team"]["members"][1]
    assert "whitespace_only" in gamer["flags"] and gamer["share"] < 0.15


def test_compare_notices_changes():
    expected = {"teams": {"t": {"model_version": "v1", "warnings": [], "imbalance": {"gini": 0.1, "label": "balanced"},
                                "members": [{"member_id": "a", "share": 0.5, "facets": {"code": 0.5}, "flags": []}]}}}
    same = json.loads(json.dumps(expected["teams"]))
    assert golden.compare(same, expected) == []
    moved = json.loads(json.dumps(same))
    moved["t"]["members"][0]["share"] = 0.53
    moved["t"]["members"][0]["flags"] = ["split_commits"]
    moved["t"]["model_version"] = "v2"
    problems = golden.compare(moved, expected)
    assert len(problems) == 3 and any("share 0.530" in p for p in problems) and any("flags" in p for p in problems)
    assert golden.compare({}, expected) == ["t: no result"]


def test_changing_the_golden_scores_needs_a_reason(tmp_path):
    with pytest.raises(ValueError, match="written reason"):
        golden.update_expected("  ", directory=tmp_path)


def test_samples_for_the_backend_team(tmp_path):
    folders = golden.write_samples(tmp_path)
    assert len(folders) == 5
    request = json.loads((folders[0] / "request.json").read_text())
    response = json.loads((folders[0] / "response.json").read_text())
    assert request["repo_path"] == "repo" and (folders[0] / "repo" / ".git").exists()
    AnalyzeResponse.model_validate(response)
