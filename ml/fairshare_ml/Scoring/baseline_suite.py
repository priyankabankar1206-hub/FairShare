"""
The seven baselines of section 5.7, all giving a share per team member (adding up to 1, or all 0 when
the baseline has nothing to count), so they can be compared with FairShare-Net on equal terms.

  B1 commit count                    B5 weighted actions with hand-set weights (Gousios et al.)
  B2 lines added                     B6 centrality on the collaboration graph (Imtiaz et al.):
  B3 lines added after removing         PageRank (b6) and betweenness (b6_betweenness)
     whitespace and comment-only     B7 FairShare-Lite (complexity x survival + review credit)
     changes (the idea of TRACE)
  B4 files touched

    table = compute_all(request)          # one row per member, in request order

B1, B2 and B4 count every commit of a mapped member exactly like baselines.compute_baseline_shares
(nothing is filtered). People who are not in request['members'] are ignored by all baselines.
"""
import re
import subprocess
from collections import Counter

import networkx as nx
import pandas as pd

from fairshare_ml.cleaning.hygiene import is_generated_path
from fairshare_ml.cleaning.read_commits import read_commits
from fairshare_ml.cleaning.syntax import language_for
from fairshare_ml.inference import _check_request, _normalise, analyze_repository
from fairshare_ml.scoring.review import counted_reviews

B5_WEIGHTS = {"commit": 1.0, "pull_request": 3.0, "review": 2.0, "issue": 1.0}  # hand-set, as in the baseline's idea
COMMENT_START = ("#", "//", "/*", "*", "*/", "<!--", '"""', "'''")
BASELINES = {
    "b1": "share of commits", "b2": "share of lines added", "b3": "share of lines added, minus blank / comment-only / moved lines",
    "b4": "share of files touched", "b5": "share of hand-weighted actions", "b6": "PageRank on the collaboration graph",
    "b6_betweenness": "betweenness on the collaboration graph", "b7": "FairShare-Lite",
}


def to_shares(counts: pd.Series) -> pd.Series:
    """Counts scaled to add up to 1; all 0.0 if the total is 0 ('nothing to count')."""
    total = counts.sum()
    return counts / total if total > 0 else counts * 0.0


# ---------------------------------------------------------------------------------------- B3

def _is_comment_only(stripped: str) -> bool:
    return stripped.startswith(COMMENT_START)


def effective_added_lines(repo_path: str) -> dict[str, int]:
    """
    {commit hash: lines added that count for B3}, for every non-merge commit.

    A line does not count if it is blank, if it only holds a comment (in a Python, Java or
    JavaScript/TypeScript file), if it sits in a generated or binary file, or if the same text
    (ignoring spacing) was also removed from the same file in the same commit: that is a
    re-indented or moved line, not new work.
    """
    process = subprocess.Popen(
        ["git", "-C", repo_path, "-c", "core.quotepath=false", "log", "--no-merges", "-p", "-U0", "--no-color",
         "--no-ext-diff", "--format=@@@COMMIT %H"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    counts: dict[str, int] = {}
    sha, path, added, removed = None, None, [], Counter()

    def finish_file():
        if sha is None or path is None or is_generated_path(path):
            return
        code = language_for(path) is not None
        for line in added:
            if not line or (code and _is_comment_only(line)):
                continue
            if removed[line] > 0:
                removed[line] -= 1
                continue
            counts[sha] += 1

    for raw in process.stdout:
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        if line.startswith("@@@COMMIT "):
            finish_file()
            sha, path, added, removed = line[10:], None, [], Counter()
            counts[sha] = 0
        elif line.startswith("diff --git "):
            finish_file()
            path, added, removed = (line.split(" b/", 1)[-1] if " b/" in line else None), [], Counter()
        elif line.startswith("Binary files"):
            path, added, removed = None, [], Counter()
        elif path is not None and line[:1] == "+" and not line.startswith("+++"):
            added.append(line[1:].strip())
        elif path is not None and line[:1] == "-" and not line.startswith("---"):
            removed[line[1:].strip()] += 1
    finish_file()
    process.wait()
    return counts


# ---------------------------------------------------------------------------------------- B6

def collaboration_graph(graph) -> nx.Graph:
    """
    Undirected graph of the developers of a RepoGraph (node = member id), weight = number of links.

    Two developers are linked by every file they both edited within 30 days (the graph's
    'coedits' edges) and by every pull request one opened and the other reviewed.
    """
    ids = graph.node_ids["developer"]
    result = nx.Graph()
    result.add_nodes_from(ids)

    def link(a: int, b: int):
        if a != b:
            weight = result.get_edge_data(ids[a], ids[b], {}).get("weight", 0)
            result.add_edge(ids[a], ids[b], weight=weight + 1)

    coedits = graph.edge_index[("developer", "coedits", "developer")]
    for a, b in zip(*coedits):
        if a < b:  # the graph stores both directions
            link(int(a), int(b))
    opened = graph.edge_index[("developer", "opened", "pull_request")]
    reviewed = graph.edge_index[("developer", "reviewed", "pull_request")]
    authors: dict[int, list] = {}
    for dev, pr in zip(*opened):
        authors.setdefault(int(pr), []).append(int(dev))
    for dev, pr in zip(*reviewed):
        for author in authors.get(int(pr), []):
            link(int(dev), author)
    return result


def centrality_shares(graph) -> pd.DataFrame:
    """PageRank (b6) and betweenness (b6_betweenness) shares per developer, index = member ids."""
    network = collaboration_graph(graph)
    ids = list(graph.node_ids["developer"])
    if not ids:
        return pd.DataFrame(columns=["b6", "b6_betweenness"])
    pagerank = pd.Series(nx.pagerank(network, weight="weight") if network.number_of_edges() else {m: 1 / len(ids) for m in ids})
    betweenness = pd.Series(nx.betweenness_centrality(network))
    return pd.DataFrame({"b6": to_shares(pagerank.reindex(ids)), "b6_betweenness": to_shares(betweenness.reindex(ids))})


# ------------------------------------------------------------------------------------ all of them

def compute_all(request: dict, graph=None) -> pd.DataFrame:
    """
    B1-B7 for one request (the format analyze_repository takes; optional 'reviews', 'pull_requests'
    and 'issues' lists are used by B5, B6 and B7).

    graph - the RepoGraph for B6; built from the request when omitted.
    Returns a table indexed by member id in request order with columns b1, b2, b3, b4, b5, b6,
    b6_betweenness, b7. B5 weights: B5_WEIGHTS. Without pull requests, reviews and issues B5 is
    just the commit count.
    """
    _check_request(request)
    members = [m["member_id"] for m in request["members"]]
    email_to_member = {_normalise(e): m["member_id"] for m in request["members"] for e in m["emails"]}
    commits = pd.DataFrame(read_commits(request["repo_path"]))
    table = pd.DataFrame(index=pd.Index(members, name="member_id"))

    if commits.empty:
        for column in ("b1", "b2", "b3", "b4", "b5"):
            table[column] = 0.0
    else:
        commits["member_id"] = commits["author_email"].fillna("").map(_normalise).map(email_to_member)
        mine = commits[commits["member_id"].notna()]
        by_member = mine.groupby("member_id")
        table["b1"] = to_shares(by_member.size().reindex(members, fill_value=0).astype(float))
        table["b2"] = to_shares(by_member["insertions"].sum().reindex(members, fill_value=0).astype(float))
        table["b4"] = to_shares(by_member["files_changed"].sum().reindex(members, fill_value=0).astype(float))
        clean = effective_added_lines(request["repo_path"])
        table["b3"] = to_shares(mine.assign(clean=mine["hash"].map(clean).fillna(0)).groupby("member_id")["clean"].sum()
                                .reindex(members, fill_value=0).astype(float))
        actions = by_member.size().reindex(members, fill_value=0).astype(float) * B5_WEIGHTS["commit"]
        for pr in request.get("pull_requests") or []:
            if pr["author"] in actions.index:
                actions[pr["author"]] += B5_WEIGHTS["pull_request"]
        for review in counted_reviews(request.get("reviews") or [], members):
            actions[review["reviewer"]] += B5_WEIGHTS["review"]
        for issue in request.get("issues") or []:
            if issue["author"] in actions.index:
                actions[issue["author"]] += B5_WEIGHTS["issue"]
        table["b5"] = to_shares(actions)

    if graph is None:
        from fairshare_ml.graph.graph_builder import build_graph
        graph = build_graph(request)
    centrality = centrality_shares(graph)
    table["b6"], table["b6_betweenness"] = centrality["b6"].reindex(members), centrality["b6_betweenness"].reindex(members)
    lite = analyze_repository(request)
    table["b7"] = [m["share"] for m in lite["members"]]
    table.attrs["model_version"] = lite["model_version"]
    return table[list(BASELINES)]
