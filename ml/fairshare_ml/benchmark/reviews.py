"""Turn a simulation's reviews into the `reviews` list that analyze_repository accepts."""
from fairshare_ml.benchmark.reposim import Simulation


def reviews_for(sim: Simulation) -> list[dict]:
    """
    One review dict per simulated review (pr = index of the reviewed commit).

    Comments are 1 to 3, chosen from the commit index so the output is always the same.
    Reviewer and author use the member ids from reposim.members_for ('m_<index>').
    submitted_at is one hour after the reviewed commit (ISO time), so weekly replays and graphs can
    leave out reviews that had not happened yet.
    """
    from datetime import datetime, timezone

    return [
        {
            "pr": r["commit"],
            "reviewer": f"m_{r['reviewer']}",
            "author": f"m_{r['author']}",
            "comments": 1 + r["commit"] % 3,
            "state": "approved",
            "submitted_at": datetime.fromtimestamp(sim.commits[r["commit"]].when + 3600, timezone.utc).isoformat(),
        }
        for r in sim.reviews
    ]


def pull_requests_for(sim: Simulation, repo_path: str, index_map=None) -> list[dict]:
    """
    One pull request record per simulated review, in the `pull_requests` request format.

    The number equals the reviewed commit's index (the same number reviews_for uses as `pr`).
    A review that belongs to an injected pull request lists all of that request's commits.
    Needs the repository written by write_repo so commit indexes can be turned into hashes.
    index_map: optional function original commit index -> index in `repo_path`, for repositories
    whose history was rewritten (see gaming transform T1).
    """
    import subprocess
    from datetime import datetime, timezone

    shas = subprocess.run(["git", "-C", repo_path, "log", "--reverse", "--format=%H"],
                          capture_output=True, text=True, check=True).stdout.split()
    index_map = index_map or (lambda i: i)
    injected = {pr["commits"][-1]: pr for pr in sim.pull_requests}
    out = []
    for r in sim.reviews:
        commit = sim.commits[r["commit"]]
        opened = datetime.fromtimestamp(commit.when, timezone.utc)
        merged = datetime.fromtimestamp(commit.when + 3600, timezone.utc)
        pr = injected.get(r["commit"])
        indexes = pr["commits"] if pr else [r["commit"]]
        out.append({
            "number": r["commit"], "author": f"m_{r['author']}", "opened_at": opened.isoformat(),
            "merged_at": merged.isoformat(), "state": "merged", "additions": 0, "deletions": 0,
            "review_rounds": pr["review_rounds"] if pr else 1,
            "commits": [shas[index_map(i)] for i in indexes], "closes": [],
        })
    return out
