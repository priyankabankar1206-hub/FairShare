"""Weekly replay of a repository: what would the scores have looked like at the end of each week?"""
import shutil
import subprocess
import tempfile
from datetime import timedelta
from pathlib import Path

from fairshare_ml.cleaning.read_commits import read_commits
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
    order = {c["hash"]: i for i, c in enumerate(commits)}
    results = []
    tmp = tempfile.mkdtemp(prefix="fairshare_replay_")
    try:
        clone = str(Path(tmp) / "clone")
        subprocess.run(["git", "clone", "-q", "--no-hardlinks", repo, clone], check=True, capture_output=True)
        for week, sha in week_cutoffs(commits):
            _git(clone, "-c", "core.autocrlf=false", "checkout", "-q", "--detach", sha)
            result = analyze_repository({**request, "repo_path": clone})
            result["week"] = week
            result["commits_so_far"] = order[sha] + 1
            results.append(result)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return results
