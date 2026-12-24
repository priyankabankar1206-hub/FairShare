"""
Review and coordination credit for FairShare-Lite (version lite-0.2).

Reviews come from the backend (GitHub API); git history alone cannot show them. Request format,
one dict per review a member wrote:
  {"pr": 12, "reviewer": "m_2", "author": "m_1", "comments": 3, "state": "approved"}

Rules (all placeholders to calibrate on real teams):
- Only one review per (pull request, reviewer) counts. Self-reviews are ignored, and so are
  reviews where the reviewer or the author is not a team member.
- Only states approved, commented and changes_requested count (not pending or dismissed).
- A review earns REVIEW_BASE points plus COMMENT_CREDIT per comment, up to MAX_COMMENTS comments.
- Coordination: each member earns COORD_WEIGHT points per teammate they are linked to. Two members
  are linked if they edited the same code or test file within COEDIT_DAYS days (the edge used by
  Imtiaz et al.), or one reviewed the other's pull request. Only counted commits make links.
- Flag 'rubber_stamp_reviews': 3 or more counted reviews, all approved with no comments.
"""
from datetime import timedelta

import pandas as pd

from fairshare_ml.cleaning.features import file_kind

REVIEW_BASE = 3.0
COMMENT_CREDIT = 0.5
MAX_COMMENTS = 6
COORD_WEIGHT = 2.0
COEDIT_DAYS = 30
RUBBER_STAMP_MIN = 3
COUNTED_STATES = {"approved", "commented", "changes_requested"}

EXTRA_COLUMNS = ["review_points", "coordination_points"]


def check_reviews(reviews: object) -> None:
    """Raise ValueError with a clear message if the reviews list is malformed."""
    if not isinstance(reviews, list):
        raise ValueError("'reviews' must be a list")
    for review in reviews:
        if (
            not isinstance(review, dict)
            or not isinstance(review.get("pr"), int) or isinstance(review.get("pr"), bool)
            or not isinstance(review.get("reviewer"), str)
            or not isinstance(review.get("author"), str)
            or not isinstance(review.get("comments"), int) or isinstance(review.get("comments"), bool)
            or review["comments"] < 0
            or not isinstance(review.get("state"), str)
        ):
            raise ValueError(
                "each review needs int 'pr', text 'reviewer' and 'author', "
                "int 'comments' (0 or more) and text 'state'"
            )


def counted_reviews(reviews: list[dict], member_ids: list[str]) -> list[dict]:
    """The reviews that earn credit, one per (pr, reviewer), in the order given."""
    members, seen, out = set(member_ids), set(), []
    for review in reviews:
        key = (review["pr"], review["reviewer"])
        if (
            review["state"].lower() not in COUNTED_STATES
            or review["reviewer"] == review["author"]
            or review["reviewer"] not in members
            or review["author"] not in members
            or key in seen
        ):
            continue
        seen.add(key)
        out.append(review)
    return out


def review_points(reviews: list[dict], member_ids: list[str]) -> pd.Series:
    """Review points per member (index = member_ids, 0.0 if none)."""
    points = dict.fromkeys(member_ids, 0.0)
    for review in counted_reviews(reviews, member_ids):
        points[review["reviewer"]] += REVIEW_BASE + COMMENT_CREDIT * min(review["comments"], MAX_COMMENTS)
    return pd.Series(points, dtype=float).reindex(member_ids)


def rubber_stampers(reviews: list[dict], member_ids: list[str]) -> set[str]:
    """Members with at least RUBBER_STAMP_MIN counted reviews, every one approved without comments."""
    by_member: dict[str, list[dict]] = {}
    for review in counted_reviews(reviews, member_ids):
        by_member.setdefault(review["reviewer"], []).append(review)
    return {
        member for member, rows in by_member.items()
        if len(rows) >= RUBBER_STAMP_MIN
        and all(r["state"].lower() == "approved" and r["comments"] == 0 for r in rows)
    }


def coedit_pairs(counted: pd.DataFrame, file_changes: pd.DataFrame, dates: dict) -> list[tuple]:
    """
    Pairs of members who edited the same code or test file within COEDIT_DAYS days.

    Returns [(member_a, member_b, path, date)] with member_a < member_b, one entry per
    (pair, file) holding the LATEST time the two were linked through that file. Sorted for a
    stable order. counted needs columns hash and member_id; dates maps a commit hash to its
    timezone-aware author date.
    """
    edits = file_changes[["hash", "path"]].merge(counted[["hash", "member_id"]], on="hash")
    edits = edits[edits["path"].map(file_kind).isin(["code", "test"])]
    window = timedelta(days=COEDIT_DAYS)
    latest: dict = {}
    for path, group in edits.assign(date=edits["hash"].map(dates)).groupby("path"):
        events = sorted(zip(group["date"], group["member_id"]), key=lambda e: e[0])
        for i, (date, member) in enumerate(events):
            for earlier_date, other in reversed(events[:i]):
                if date - earlier_date > window:
                    break
                if other != member:
                    key = (min(member, other), max(member, other), path)
                    latest[key] = max(latest.get(key, date), date)
    return sorted((a, b, path, date) for (a, b, path), date in latest.items())


def coordination_links(
    counted: pd.DataFrame, file_changes: pd.DataFrame, dates: dict, reviews: list[dict], member_ids: list[str]
) -> dict[str, set[str]]:
    """
    {member: set of linked teammates}.

    counted      - counted commits (columns hash, member_id)
    file_changes - table with hash and path
    dates        - {commit hash: timezone-aware author date}
    """
    links: dict[str, set[str]] = {m: set() for m in member_ids}

    for review in counted_reviews(reviews, member_ids):
        links[review["reviewer"]].add(review["author"])
        links[review["author"]].add(review["reviewer"])

    for a, b, _, _ in coedit_pairs(counted, file_changes, dates):
        links[a].add(b)
        links[b].add(a)
    return links


def review_and_coordination(
    reviews: list[dict], counted: pd.DataFrame, file_changes: pd.DataFrame, dates: dict, member_ids: list[str]
) -> tuple[pd.DataFrame, set[str]]:
    """(table with review_points and coordination_points per member, rubber-stamp members)."""
    links = coordination_links(counted, file_changes, dates, reviews, member_ids)
    table = pd.DataFrame(index=pd.Index(member_ids))
    table["review_points"] = review_points(reviews, member_ids)
    table["coordination_points"] = [COORD_WEIGHT * len(links[m]) for m in member_ids]
    return table, rubber_stampers(reviews, member_ids)
