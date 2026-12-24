"""Weekly replay of a repository: what would the scores have looked like at the end of each week?"""
import subprocess
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fairshare_ml.cleaning.read_commits import read_commits
from fairshare_ml.fsutil import remove_tree
from fairshare_ml.inference import analyze_repository


def _git(repo: str, *args: str) -> str:
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, check=True, text=True).stdout


def week_cutoffs(commits: list[dict]) -> list[tuple[int, str]]:
    """
    (week_number, last commit hash up to the end of that week), weeks counted from the
    first commit (week 1 = first 7 days). Weeks with no new commit repeat the previous hash.
    """
    if not commits:
        return []
    start = commits[0]["author_date"]
    last_week = (commits[-1]["author_date"] - start) // timedelta(days=7) + 1
    out, i, current = [], 0, None
    for week in range(1, last_week + 1):
        end = start + timedelta(days=7 * week)
        while i < len(commits) and commits[i]["author_date"] < end:
            current = commits[i]["hash"]
            i += 1
        if current is not None:
            out.append((week, current))
    return out


def _reviews_until(request: dict, moment) -> dict:
    """{'reviews': those submitted by `moment`} (reviews without a submitted_at are kept), or {} if the request has none."""
    if request.get("reviews") is None:
        return {}
    def happened(review):
        when = review.get("submitted_at")
        if not when:
            return True
        when = datetime.fromisoformat(when.replace("Z", "+00:00"))
        return (when if when.tzinfo else when.replace(tzinfo=timezone.utc)) <= moment
    return {"reviews": [r for r in request["reviews"] if happened(r)]}


def replay_weekly(request: dict) -> list[dict]:
    """
    Run analyze_repository on the repository as it stood at the end of each week.

    Each result is the normal response plus 'week' and 'commits_so_far'. A temporary
    clone is checked out at each cutoff so survival and duplicate detection only see
    the past (no peeking at the final code). The clone is deleted afterwards.
    Same request format as analyze_repository.
    """
    repo = request["repo_path"]
    commits = read_commits(repo)
    start = commits[0]["author_date"] if commits else None
    order = {c["hash"]: i for i, c in enumerate(commits)}
    results = []
    tmp = tempfile.mkdtemp(prefix="fairshare_replay_")
    try:
        clone = str(Path(tmp) / "clone")
        subprocess.run(["git", "clone", "-q", "--no-hardlinks", "-c", "core.autocrlf=false", repo, clone], check=True, capture_output=True)
        for week, sha in week_cutoffs(commits):
            _git(clone, "-c", "core.autocrlf=false", "checkout", "-q", "-f", "--detach", sha)
            result = analyze_repository({**request, "repo_path": clone, **_reviews_until(request, start + timedelta(days=7 * week))})
            result["week"] = week
            result["commits_so_far"] = order[sha] + 1
            results.append(result)
    finally:
        remove_tree(tmp)
    return results


def iter_weekly_checkouts(repo_path: str):
    """
    Yield (week, commits_so_far, clone_path) for each week of history, with a temporary clone
    checked out at the last commit of that week. The clone is reused and removed afterwards, so
    use each path only inside the loop body. Same weeks as replay_weekly.
    """
    commits = read_commits(repo_path)
    order = {c["hash"]: i for i, c in enumerate(commits)}
    tmp = tempfile.mkdtemp(prefix="fairshare_weekly_")
    try:
        clone = str(Path(tmp) / "clone")
        subprocess.run(["git", "clone", "-q", "--no-hardlinks", "-c", "core.autocrlf=false", repo_path, clone], check=True, capture_output=True)
        for week, sha in week_cutoffs(commits):
            _git(clone, "-c", "core.autocrlf=false", "checkout", "-q", "-f", "--detach", sha)
            yield week, order[sha] + 1, clone
    finally:
        remove_tree(tmp)
