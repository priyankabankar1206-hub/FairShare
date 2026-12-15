"""
Early-warning experiment (RQ3).

  python scripts_build_corpus.py 0 40      # repeat for 40-80, 80-120 ... (run on your own machine)
  python run_early_warning.py              # evaluates with team-level cross-validation
"""
import glob, json
from fairshare_ml.early_warning.forecaster import *

teams = [json.load(open(f))["snapshots"] for f in sorted(glob.glob("data/early_warning/team_*.json"))]
X, y, groups, weeks = build_dataset(teams)
print(f"{len(teams)} teams, {len(y)} team-weeks, {y.mean():.0%} end imbalanced")
proba = out_of_fold_probabilities(X, y, groups)
print("lead time @ precision>=0.8:", lead_time_at_precision(proba, y, groups, weeks))
print("importance:", feature_importance(make_model().fit(X, y)))
