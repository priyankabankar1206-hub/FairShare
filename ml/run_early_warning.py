"""
Early-warning experiment (RQ3): does a learned forecaster beat 'alert when Gini is already high'?

  python scripts_build_corpus.py 0 100 8       # builds data/early_warning/team_*.json (resumable, set EW_DIR to change folder)
  python run_early_warning.py --save models/forecaster.json   # optional: keep the model
  python run_early_warning.py                  # team-level cross-validation, 5 seeds
"""
import glob, json, os, sys
import numpy as np
from fairshare_ml.early_warning.forecaster import (
    build_dataset, feature_importance, lead_time_at_precision, make_model, out_of_fold_probabilities, persistence_scores,
)

folder = os.environ.get("EW_DIR", "data/early_warning")
teams = [json.load(open(f))["snapshots"] for f in sorted(glob.glob(f"{folder}/team_*.json"))]
X, y, groups, weeks = build_dataset(teams)
print(f"{len(teams)} teams, {len(y)} team-weeks, {y.mean():.0%} end imbalanced\n")
show = lambda r: f"precision {r['precision']:.2f}  recall {r['recall']:.2f}  lead {r['mean_lead_weeks']:.1f} weeks  ({r['n_alerted']} teams alerted)"
print("persistence:", show(lead_time_at_precision(persistence_scores(X), y, groups, weeks)))
for kind in ("logistic", "gb"):
    runs = [lead_time_at_precision(out_of_fold_probabilities(X, y, groups, seed=s, kind=kind), y, groups, weeks) for s in range(5)]
    mean = {k: float(np.mean([r[k] for r in runs])) for k in ("precision", "recall", "mean_lead_weeks", "n_alerted")}
    print(f"{kind:11s} (mean of 5 seeds):", show(mean))
if "--save" in sys.argv:
    from fairshare_ml.early_warning.alerts import save_forecaster
    path = sys.argv[sys.argv.index("--save") + 1]
    print("\nsaved", save_forecaster(make_model().fit(X, y), path))
print("\nfeatures used by the logistic model:", {k: round(v, 3) for k, v in list(feature_importance(make_model().fit(X, y)).items())[:6]})
