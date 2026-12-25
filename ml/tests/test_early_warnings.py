"""Per-person warnings, the team forecast and the stricter wording guard."""
from datetime import datetime, timedelta

import pytest

from fairshare_ml import service
from fairshare_ml.benchmark.reposim import members_for, simulate, write_repo
from fairshare_ml.early_warning import alerts
from fairshare_ml.explain.verify import explain, rejection_reason

NOW = datetime(2026, 3, 1)


def snaps(*shares):
    return [{"week": i + 1, "as_of": f"2026-01-{7 * (i + 1):02d}", "warnings": [],
             "members": [{"member_id": f"m{j}", "share": s, "facets": {"review": 0}} for j, s in enumerate(row)]}
            for i, row in enumerate(shares)]


def test_person_warnings():
    history = snaps([0.5, 0.5], [0.6, 0.4], [0.8, 0.2], [0.9, 0.1])
    found = alerts.person_warnings(history, {"m0": NOW, "m1": NOW - timedelta(days=20)}, NOW)
    assert found[0]["warnings"] == []
    assert [w["type"] for w in found[1]["warnings"]] == ["inactive", "falling_share", "low_share"]
    assert found[1]["warnings"][0]["facts"] == {"days": 20}


def test_rule_and_saved_forecaster(tmp_path):
    uneven, even = snaps([0.95, 0.05]), snaps([0.5, 0.5])
    assert alerts.team_forecast(uneven)["alert"] and not alerts.team_forecast(even)["alert"]
    pytest.importorskip("sklearn")
    from fairshare_ml.early_warning.forecaster import build_dataset, make_model
    X, y, _, _ = build_dataset([uneven * 2, even * 2] * 3)
    model = make_model().fit(X, y)
    loaded = alerts.load_forecaster(alerts.save_forecaster(model, tmp_path / "f.json"))
    result = alerts.team_forecast(uneven, loaded)
    from fairshare_ml.early_warning.features import feature_matrix
    assert result["probability"] == pytest.approx(model.predict_proba(feature_matrix(uneven))[0, 1])


def test_service(tmp_path, monkeypatch):
    monkeypatch.delenv("FAIRSHARE_FORECASTER", raising=False)
    sim = simulate(["heavy_lifter", "steady", "free_rider"], 2, weeks=5)
    request = {"team_id": "t", "repo_path": str(write_repo(sim, tmp_path / "r")), "members": members_for(sim)}
    result = service.early_warnings(request)
    assert result["forecast"]["source"] == "imbalance_rule" and len(result["members"]) == 3
    broken = service.early_warnings(request, forecaster_path=tmp_path / "missing.json")
    assert "forecaster_unavailable" in broken["warnings"] and broken["forecast"]["source"] == "imbalance_rule"


TEMPLATE = "Commit 3f2a9c1 added 3 functions and raised complexity by 5."


@pytest.mark.parametrize("bad", [
    "Commit 3f2a9c1 added 3 tests and raised complexity by 5.",
    "Commit 3f2a9c1 added 5 functions and raised complexity by 3.",
    "Commit 3f2a9c1 added 3 functions.",
    "Commit 3f2a9c1 did not add 3 functions but raised complexity by 5.",
    "Commit 3f2a9c1 added 3 excellent functions and raised complexity by 5.",
    "Commit 3f2a9c1 added 3 functions to main.py and raised complexity by 5.",
    "",
])
def test_guard_rejects_changed_meaning(bad):
    assert rejection_reason(bad, TEMPLATE) is not None
    assert explain(TEMPLATE, lambda s: bad)["source"] == "template"


def test_guard_accepts_a_plain_rewording():
    good = "In commit 3f2a9c1, three functions were introduced and complexity went up by 5."
    assert rejection_reason(good, TEMPLATE) is None
