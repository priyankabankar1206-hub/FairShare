from datetime import date

import pandas as pd

from fairshare_ml.cleaning.features import extract_features
from fairshare_ml.cleaning.read_commits import FILE_CHANGE_COLUMNS, read_commits, read_file_changes
from fairshare_ml.scoring.flags import split_commit_members
from fairshare_ml.scoring.lite import (
    MODEL_VERSION,
    MODEL_VERSION_REVIEWS,
    POINT_COLUMNS,
    commit_points,
    evidence_reason,
    score_members,
    score_members_with_reviews,
)
from fairshare_ml.scoring.review import check_reviews, review_and_coordination

MAX_EVIDENCE = 5
FACETS = ("code", "review", "testing", "docs", "coordination")


def gini_coefficient(shares: list[float]) -> float:
    """
    How unevenly work is spread: 0.0 = perfectly even, higher = more
    concentrated in few people. Teams of one, or all-zero shares, give 0.0.

    Example: [0.5, 0.5] -> 0.0;  [1.0, 0.0] -> 0.5.
    """
    total = sum(shares)
    if len(shares) < 2 or total == 0:
        return 0.0
    spread = sum(abs(a - b) for a in shares for b in shares)
    return spread / (2 * len(shares) * total)


def imbalance_label(gini: float) -> str:
    """
    Turn a Gini value into 'balanced', 'watch' or 'at risk'.
    The cut-offs (0.25 and 0.40) are the placeholders from the project
    documentation and still need calibrating on real teams.
    """
    if gini < 0.25:
        return "balanced"
    if gini <= 0.40:
        return "watch"
    return "at risk"


def _normalise(email: object) -> str:
    """Make an email comparable: text, no spaces, lower-case."""
    return str(email).strip().lower()


def _check_request(request: dict) -> None:
    """Raise ValueError with a clear message if the request is malformed."""
    if not isinstance(request, dict):
        raise ValueError("request must be a dict")
    for key in ("team_id", "repo_path"):
        if not isinstance(request.get(key), str) or not request[key].strip():
            raise ValueError(f"request needs a non-empty text field '{key}'")

    members = request.get("members")
    if not isinstance(members, list) or not members:
        raise ValueError("request needs a non-empty list 'members'")

    if request.get("reviews") is not None:
        check_reviews(request["reviews"])

    seen_ids: set[str] = set()
    seen_emails: set[str] = set()
    for member in members:
        if (
            not isinstance(member, dict)
            or not isinstance(member.get("member_id"), str)
            or not isinstance(member.get("emails"), list)
        ):
            raise ValueError("each member needs a 'member_id' and a list 'emails'")
        if member["member_id"] in seen_ids:
            raise ValueError(f"duplicate member_id: {member['member_id']}")
        seen_ids.add(member["member_id"])
        for email in member["emails"]:
            key = _normalise(email)
            if key in seen_emails:
                raise ValueError("an email is listed for more than one member")
            seen_emails.add(key)


def _evidence(rows: pd.DataFrame) -> list[dict]:
    """The member's biggest commits (by points), each with a plain reason."""
    top = rows[rows["points"] > 0].sort_values("points", ascending=False, kind="stable")
    return [
        {"commit": row["hash"][:7], "reason": evidence_reason(row)}
        for _, row in top.head(MAX_EVIDENCE).iterrows()
    ]


def analyze_repository(request: dict, progress=None) -> dict:
    """
    Score every team member's contribution in a local git repository.

    request (a dict matching the backend's AIMLAnalysisRequest):
      team_id    - text, copied into the response
      repo_path  - folder of the cloned repository
      members    - [{"member_id": "m_1", "emails": ["a@uni.edu", ...]}, ...]
                   every email a member has committed with, bots left out
    reviews    - optional, see scoring/review.py. When present the review and coordination
                 facets are real, they count in the share, and model_version is 'lite-0.2'
                 (flag 'rubber_stamp_reviews' added). When absent: 'lite-0.1', both facets 0.0.
    Other fields (repo_url, head_commit_sha, week_number, extra_parameters)
    are accepted and ignored for now.

    Returns a dict matching the backend's AIMLAnalysisResponse. Members come
    back in the order they were sent. Shares add up to 1.0, except when there
    is not enough data (fewer than 2 counted commits): then every share and
    facet is 0.0 and 'warnings' contains 'insufficient_data'.
    'unmapped_authors' is added when a commit author is not in the member
    list. Member flags (shown openly, they do not change the score):
    'duplicated_code' (copied a function written earlier), 'generated_files'
    (committed lock files or build output), 'whitespace_only' (a commit that
    only changed whitespace) and 'split_commits' (a burst of tiny commits).

    'whitespace_only' also covers commits that only change comments or consistently rename
    names (the flag name is kept so the contract does not change).

    progress - optional function (stage: str, fraction: float) called a few times while the
    analysis runs, fractions growing from 0 to 1 (for a job-progress endpoint).

    Raises ValueError for a malformed request, and the errors of
    read_commits() (FileNotFoundError, NotADirectoryError, ValueError) for a
    bad repo_path.
    """
    tick = progress or (lambda stage, fraction: None)
    _check_request(request)
    tick("reading_history", 0.02)
    members = request["members"]
    member_ids = [member["member_id"] for member in members]
    email_to_member = {
        _normalise(email): member["member_id"]
        for member in members
        for email in member["emails"]
    }

    commits = read_commits(request["repo_path"])
    tick("cleaning_and_features", 0.05)
    scored = commit_points(extract_features(request["repo_path"], commits))
    tick("scoring", 0.85)
    scored["member_id"] = scored["author_email"].map(_normalise).map(email_to_member)

    real_people = ~scored["flag"].isin(["bot", "merge"])
    has_unmapped = bool((real_people & scored["member_id"].isna()).any())
    counted = scored[(scored["flag"] == "substantive") & scored["member_id"].notna()]
    dates = {c["hash"]: c["author_date"] for c in commits}
    flagged_by = {
        "duplicated_code": set(scored.loc[scored["duplicate_lines"] > 0, "member_id"].dropna()),
        "generated_files": set(scored.loc[scored["flag"] == "generated", "member_id"].dropna()),
        "whitespace_only": set(scored.loc[scored["flag"] == "no_op", "member_id"].dropna()),
        "split_commits": split_commit_members(
            counted.assign(author_date=counted["hash"].map(dates))
        ),
    }
    points = counted.groupby("member_id")[POINT_COLUMNS].sum().reindex(member_ids, fill_value=0.0)
    reviews = request.get("reviews")
    if reviews is None:
        scores, version = score_members(points), MODEL_VERSION
    else:
        extra, rubber_stamp = review_and_coordination(
            reviews, counted,
            pd.DataFrame(read_file_changes(request["repo_path"]), columns=FILE_CHANGE_COLUMNS),
            dates, member_ids,
        )
        scores = score_members_with_reviews(points.join(extra))
        version = MODEL_VERSION_REVIEWS
        flagged_by["rubber_stamp_reviews"] = rubber_stamp
    insufficient = len(counted) < 2 or points.to_numpy().sum() == 0
    if insufficient:
        scores = scores * 0.0

    reports = [
        {
            "member_id": member_id,
            "share": float(scores.loc[member_id, "share"]),
            "facets": {name: float(scores.loc[member_id, name]) for name in FACETS},
            "flags": sorted(name for name, who in flagged_by.items() if member_id in who),
            "evidence": _evidence(counted[counted["member_id"] == member_id]),
        }
        for member_id in member_ids
    ]

    gini = gini_coefficient([report["share"] for report in reports])
    warnings = [
        name
        for name, active in (("insufficient_data", insufficient), ("unmapped_authors", has_unmapped))
        if active
    ]

    as_of = (
        max(c["author_date"] for c in commits).date().isoformat()
        if commits else date.today().isoformat()
    )

    tick("done", 1.0)
    return {
        "team_id": request["team_id"],
        "model_version": version,
        "as_of": as_of,
        "members": reports,
        "imbalance": {"gini": gini, "label": imbalance_label(gini)},
        "warnings": warnings,
    }
