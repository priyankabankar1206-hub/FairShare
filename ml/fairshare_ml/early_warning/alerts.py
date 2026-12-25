"""
Early warnings for a team and for each person (section 5.10).

Person warnings are plain rules on the history, so a person can check every one:
  inactive       no commit for INACTIVE_DAYS or more, counted back from the team's newest commit
  falling_share  share fell by FALL or more over the last 3 weekly snapshots
  low_share      share below LOW_PART of an equal split
The team forecast is by default the rule 'the imbalance (Gini) is already above FINAL_GINI_LABEL',
which worked as well as the learned model on simulated teams. A learned logistic model can be used
instead (save_forecaster / run_early_warning.py --save). It is stored as JSON: loading it runs no code
and needs no scikit-learn.

All thresholds are placeholders: none of this has been validated on real teams.
"""
import json
import math
from pathlib import Path

from fairshare_ml.early_warning.features import FEATURE_NAMES, FINAL_GINI_LABEL, team_features

INACTIVE_DAYS = 14
FALL = 0.10
LOW_PART = 0.5


def person_warnings(snapshots: list[dict], last_commit: dict, newest) -> list[dict]:
    """
    [{"member_id", "warnings": [{"type", "text", "facts"}]}] for every member of the last snapshot.
    last_commit: {member_id: datetime of the member's newest commit}; newest: the team's newest commit.
    """
    now = snapshots[-1]["members"]
    equal = 1 / len(now) if now else 0.0
    result = []
    for member in now:
        name, share, found = member["member_id"], member["share"], []

        def warn(kind, text, **facts):
            found.append({"type": kind, "text": text, "facts": facts})

        if name not in last_commit:
            warn("inactive", "No commit found for this person.")
        else:
            days = (newest - last_commit[name]).days
            if days >= INACTIVE_DAYS:
                warn("inactive", f"No commit in the last {days} days of the project history.", days=days)
        if len(snapshots) >= 4:
            before = next((m["share"] for m in snapshots[-4]["members"] if m["member_id"] == name), 0.0)
            if before - share >= FALL:
                warn("falling_share", f"Share went from {before:.0%} to {share:.0%} over 3 weeks. "
                     "This can also happen when teammates do more.", before=round(before, 4), now=round(share, 4))
        if len(now) > 1 and share < LOW_PART * equal:
            warn("low_share", f"Share is {share:.0%}; an equal split would be {equal:.0%}.",
                 share=round(share, 4), equal=round(equal, 4))
        result.append({"member_id": name, "warnings": found})
    return result


def save_forecaster(pipeline, path) -> Path:
    """Save the logistic pipeline of forecaster.make_model (already fitted) as JSON."""
    scaler, model = pipeline[0], pipeline[-1]
    data = {"features": FEATURE_NAMES, "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
            "coef": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]), "threshold": 0.5}
    path = Path(path)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return path


def load_forecaster(path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("features") != FEATURE_NAMES:
        raise ValueError("the forecaster was trained with different features; train it again")
    return data


def team_forecast(snapshots: list[dict], forecaster: dict | None = None) -> dict:
    """
    {"alert", "source": "imbalance_rule" | "forecaster", "probability" (None for the rule), "text",
    "validated_on_real_teams": False} about whether the team will end imbalanced.
    """
    features = team_features(snapshots, len(snapshots) - 1)
    if forecaster is None:
        alert = features["gini_now"] > FINAL_GINI_LABEL
        text = ("Work is unevenly spread now." if alert else "Work is not strongly uneven now.")
        source, probability = "imbalance_rule", None
    else:
        z = forecaster["intercept"] + sum(
            c * (features[n] - m) / s for n, c, m, s in
            zip(FEATURE_NAMES, forecaster["coef"], forecaster["mean"], forecaster["scale"]))
        probability = 1 / (1 + math.exp(-max(-500.0, min(500.0, z))))
        alert = probability >= forecaster["threshold"]
        text = f"Estimated chance that the team ends unbalanced: {probability:.0%}."
        source = "forecaster"
    return {"alert": bool(alert), "source": source, "probability": probability, "text": text,
            "validated_on_real_teams": False}
