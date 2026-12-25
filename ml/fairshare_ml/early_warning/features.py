"""Per-team features from weekly snapshots (section 5.10 of the project documentation)."""
from datetime import date

import numpy as np

from fairshare_ml.inference import gini_coefficient

FINAL_GINI_LABEL = 0.40  # 'at risk' cut-off from the project documentation (placeholder)

FEATURE_NAMES = [
    "week", "gini_now", "gini_trend_3w", "top_share", "min_share",
    "share_trend_min_3w", "share_trend_top_3w",
    "max_days_inactive", "mean_days_inactive", "active_members_frac",
    "review_participation", "insufficient",
]


def _days(a: str, b: str) -> int:
    return (date.fromisoformat(a) - date.fromisoformat(b)).days


def _slope(values: list[float]) -> float:
    """Least-squares slope per week of the last values (0.0 if fewer than 2)."""
    if len(values) < 2:
        return 0.0
    return float(np.polyfit(np.arange(len(values)), values, 1)[0])


def team_features(snapshots: list[dict], upto: int) -> dict:
    """
    Features describing the team using only snapshots[0..upto] (inclusive).

    Uses: spread of shares (Gini) and its 3-week trend, biggest and smallest share,
    their 3-week slopes, days since each member's last share increase (a proxy for
    'last substantive commit', computed from snapshots so no extra git access is needed),
    the fraction of members still active, and the fraction of members with review credit.
    """
    past = snapshots[: upto + 1]
    ids = [m["member_id"] for m in past[-1]["members"]]
    shares = {i: [] for i in ids}
    review = {i: 0.0 for i in ids}
    for snap in past:
        by_id = {m["member_id"]: m for m in snap["members"]}
        for i in ids:
            member = by_id.get(i)
            shares[i].append(member["share"] if member else 0.0)
            if member:
                review[i] = max(review[i], member["facets"]["review"])

    # Share changes can come from others growing, so activity = a rise in the member's own
    # share OR the first time any share exists; fall back to 'never active' (age of project).
    as_of = past[-1]["as_of"]
    inactive = []
    for i in ids:
        last_active = None
        for k, snap in enumerate(past):
            prev = shares[i][k - 1] if k else 0.0
            if shares[i][k] > prev + 1e-9:
                last_active = snap["as_of"]
        inactive.append(_days(as_of, last_active) if last_active else _days(as_of, past[0]["as_of"]) + 7)

    ginis = [gini_coefficient([m["share"] for m in s["members"]]) for s in past]
    current = [shares[i][-1] for i in ids]
    window = lambda i: shares[i][-3:]
    return {
        "week": float(past[-1]["week"]),
        "gini_now": ginis[-1],
        "gini_trend_3w": _slope(ginis[-3:]),
        "top_share": max(current),
        "min_share": min(current),
        "share_trend_min_3w": min(_slope(window(i)) for i in ids),
        "share_trend_top_3w": max(_slope(window(i)) for i in ids),
        "max_days_inactive": float(max(inactive)),
        "mean_days_inactive": float(np.mean(inactive)),
        "active_members_frac": float(np.mean([d <= 14 for d in inactive])),
        "review_participation": float(np.mean([review[i] > 0 for i in ids])),
        "insufficient": float("insufficient_data" in past[-1].get("warnings", [])),
    }


def feature_matrix(snapshots: list[dict]) -> np.ndarray:
    """One row per week, columns in FEATURE_NAMES order."""
    return np.array(
        [[team_features(snapshots, k)[n] for n in FEATURE_NAMES] for k in range(len(snapshots))]
    )
