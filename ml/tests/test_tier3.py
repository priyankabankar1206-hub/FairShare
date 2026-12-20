import random

import numpy as np
import pytest

from fairshare_ml.authorship.check import MIN_PER_AUTHOR, check_authorship
from fairshare_ml.cleaning.syntax import parse_functions
from fairshare_ml.early_warning.features import FEATURE_NAMES, feature_matrix, team_features
from fairshare_ml.early_warning.forecaster import build_dataset, final_label, lead_time_at_precision
from fairshare_ml.early_warning.snapshots import week_cutoffs
from fairshare_ml.encoder.pairs import flip_condition, make_pairs, pad_comments, reformat, rename_identifiers
from fairshare_ml.explain.verify import explain, is_faithful

BIG = (
    "def f(x, y):\n    total = 0\n    for i in range(x):\n        if i > y:\n            total += i * 2\n"
    "        elif i == y:\n            total -= 1\n        else:\n            total += y\n    return total\n"
)


def snap(week, shares, day, review=0.0, warnings=()):
    return {"week": week, "as_of": f"2026-01-{day:02d}", "warnings": list(warnings),
            "members": [{"member_id": f"m{i}", "share": s, "facets": {"review": review}} for i, s in enumerate(shares)]}


def test_features_have_all_names_and_detect_concentration():
    snaps = [snap(1, [0.5, 0.5], 7), snap(2, [0.7, 0.3], 14), snap(3, [0.9, 0.1], 21)]
    f = team_features(snaps, 2)
    assert set(f) == set(FEATURE_NAMES)
    assert f["gini_trend_3w"] > 0 and f["share_trend_min_3w"] < 0 and f["top_share"] == 0.9


def test_features_only_use_the_past():
    snaps = [snap(1, [0.5, 0.5], 7), snap(2, [0.5, 0.5], 14), snap(3, [1.0, 0.0], 21)]
    assert team_features(snaps, 1) == team_features(snaps[:2], 1)


def test_inactive_member_has_growing_days_inactive():
    snaps = [snap(1, [0.5, 0.5], 7), snap(2, [0.6, 0.4], 14), snap(3, [0.6, 0.4], 28)]
    # shares of m1 fall/never rise after week 1 -> inactive since week 1 (day 7)
    assert team_features(snaps, 2)["max_days_inactive"] >= 14


def test_feature_matrix_shape():
    assert feature_matrix([snap(1, [0.5, 0.5], 7), snap(2, [0.6, 0.4], 14)]).shape == (2, len(FEATURE_NAMES))


def test_final_label_uses_gini_threshold():
    assert final_label([snap(1, [0.5, 0.5], 7)]) == 0
    assert final_label([snap(1, [1.0, 0.0, 0.0], 7)]) == 1


def test_lead_time_perfect_model():
    # 4 teams x 3 weeks; positives (teams 0,1) get probability 0.9 from week 1, negatives 0.1
    groups = np.repeat([0, 1, 2, 3], 3)
    weeks = np.tile([1, 2, 3], 4)
    y = np.repeat([1, 1, 0, 0], 3)
    proba = np.where(y == 1, 0.9, 0.1).astype(float)
    r = lead_time_at_precision(proba, y, groups, weeks)
    assert r["precision"] == 1.0 and r["recall"] == 1.0 and r["mean_lead_weeks"] == 2.0


def test_lead_time_unreachable_precision():
    groups = np.repeat([0, 1], 2)
    weeks = np.tile([1, 2], 2)
    y = np.array([1, 1, 0, 0])
    r = lead_time_at_precision(np.array([0.5, 0.5, 0.5, 0.5]), y, groups, weeks)
    assert r["threshold"] is None or r["precision"] >= 0.8


def test_dataset_stacks_rows():
    teams = [[snap(1, [0.5, 0.5], 7), snap(2, [0.5, 0.5], 14)], [snap(1, [1, 0], 7), snap(2, [1, 0], 14)]]
    X, y, g, w = build_dataset(teams)
    assert X.shape[0] == 4 and list(y) == [0, 0, 1, 1] and list(g) == [0, 0, 1, 1]


def test_week_cutoffs_empty():
    assert week_cutoffs([]) == []


def _digest(code):
    return [s.digest for s in parse_functions("a.py", code)]


def test_gaming_transforms_keep_the_syntax_fingerprint():
    rng = random.Random(1)
    base = _digest(BIG)
    assert base
    for transform in (pad_comments, reformat, rename_identifiers):
        assert _digest(transform(BIG, rng)) == base, transform.__name__


def test_hard_negative_changes_the_fingerprint():
    assert _digest(flip_condition(BIG, random.Random(0))) != _digest(BIG)
    assert flip_condition("def g():\n    return 1\n", random.Random(0)) is None


def test_make_pairs_skips_broken_code():
    pairs = make_pairs([BIG, "def broken(:"], seed=0)
    assert len(pairs) == 1 and pairs[0]["anchor"] == BIG


def test_explain_keeps_faithful_rewording_and_rejects_invented_facts():
    s = "Commit 3f2a9c1 added 3 functions, 85% of its lines survive"
    assert explain(s, lambda x: x.replace("added", "introduced"))["source"] == "reworded"
    bad = explain(s, lambda x: x + ", touching 12 files")
    assert bad["source"] == "template" and bad["rejected"]
    assert explain(s, lambda x: x.replace("3 functions", "three functions"))["source"] == "reworded"
    assert explain(s, lambda x: x.replace("3 functions", "five functions"))["rejected"]


def test_explain_survives_a_failing_rewriter():
    def boom(_):
        raise RuntimeError("api down")
    assert explain("Added 2 lines", boom) == {"text": "Added 2 lines", "source": "template", "rejected": True}
    assert not is_faithful("Added 9 lines", "Added 2 lines")


def test_authorship_needs_enough_functions():
    rows = [{"path": "a.py", "start": i, "owner": "m1", "features": {"size": 30.0}} for i in range(MIN_PER_AUTHOR)]
    assert check_authorship(rows)["status"] == "insufficient_data"


def test_authorship_flags_a_function_in_the_wrong_style():
    rng = np.random.default_rng(0)
    rows = []
    for owner, key in (("m1", "t:if_statement"), ("m2", "t:for_statement")):
        for i in range(20):
            rows.append({"path": f"{owner}.py", "start": i, "owner": owner,
                         "features": {key: 0.3 + rng.normal(0, 0.01), "size": 30.0, "depth": 6.0}})
    rows.append({"path": "m1.py", "start": 99, "owner": "m1",
                 "features": {"t:for_statement": 0.3, "size": 30.0, "depth": 6.0}})
    result = check_authorship(rows)
    assert result["status"] == "ok" and result["accuracy"] > 0.9
    assert any(e["start"] == 99 and e["predicted"] == "m2" for e in result["inconsistent"])


def test_info_nce_prefers_matching_pairs():
    try:
        import torch
    except Exception as error:  # missing, or installed but broken
        pytest.skip(f"torch is not usable here: {error}")
    from fairshare_ml.encoder.contrastive import info_nce
    a = torch.eye(4)
    assert info_nce(a, a).item() < info_nce(a, a.flip(0)).item()


def test_weekly_replay_does_not_use_reviews_from_the_future(tmp_path):
    from fairshare_ml.benchmark.reposim import members_for, simulate, write_repo
    from fairshare_ml.benchmark.reviews import reviews_for
    from fairshare_ml.early_warning.snapshots import _reviews_until, replay_weekly
    sim = simulate(["steady", "reviewer", "heavy_lifter"], 3, weeks=3)
    repo = write_repo(sim, tmp_path / "r")
    reviews = reviews_for(sim)
    request = {"team_id": "t", "repo_path": str(repo), "members": members_for(sim), "reviews": reviews}
    snapshots = replay_weekly(request)
    assert [s["model_version"] for s in snapshots] == ["lite-0.2"] * len(snapshots)
    credit = [sum(m["facets"]["review"] > 0 for m in s["members"]) for s in snapshots]
    assert credit[0] <= credit[-1]
    first = _reviews_until(request, __import__("datetime").datetime.fromisoformat(reviews[0]["submitted_at"]) - __import__("datetime").timedelta(seconds=1))
    assert len(first["reviews"]) == 0 and _reviews_until({"repo_path": "x"}, None) == {}
    assert len(_reviews_until(request, __import__("datetime").datetime.fromisoformat(reviews[-1]["submitted_at"]))["reviews"]) == len(reviews)


def test_forecaster_kinds_and_the_persistence_baseline():
    from fairshare_ml.early_warning.forecaster import make_model, out_of_fold_probabilities, persistence_scores, feature_importance
    teams = [[snap(1, [0.5, 0.5], 7), snap(2, [0.5, 0.5], 14), snap(3, [0.5, 0.5], 21)] if i % 2 else
             [snap(1, [0.8, 0.2], 7), snap(2, [0.9, 0.1], 14), snap(3, [0.95, 0.05], 21)] for i in range(8)]
    X, y, g, w = build_dataset(teams)
    assert persistence_scores(X).tolist() == X[:, FEATURE_NAMES.index("gini_now")].tolist()
    for kind in ("logistic", "gb"):
        proba = out_of_fold_probabilities(X, y, g, folds=4, kind=kind)
        assert proba.shape == y.shape and ((proba >= 0) & (proba <= 1)).all()
        assert ((proba > 0.5) == y).mean() == 1.0                      # perfectly separable
        importance = feature_importance(make_model(kind=kind).fit(X, y))
        assert set(importance) == set(FEATURE_NAMES) and sum(importance.values()) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="unknown model kind"):
        make_model(kind="svm")
