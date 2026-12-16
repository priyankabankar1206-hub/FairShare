"""
Graph builder (section 5.4): one typed, timestamped graph per repository and per week of history.

    graph = build_graph(request)                       # the whole repository
    graphs = build_weekly_graphs(request)              # one graph per week, no peeking ahead
    write_graphs(request, "data/t_001/graphs")         # repo.pt / week_1.pt ... (or .npz)

The request is the one analyze_repository takes, plus optional lists from the GitHub API:

  reviews       [{"pr", "reviewer", "author", "comments", "state"}]  (see scoring/review.py;
                optional "submitted_at" ISO time)
  pull_requests [{"number", "author" (member id), "opened_at" ISO time, "merged_at" ISO time or
                 None, "state", "additions", "deletions", "review_rounds", "commits": [sha, ...],
                 "closes": [issue numbers]}]
  issues        [{"number", "author", "labels": [text], "opened_at", "closed_at" or None}]

Nodes: developer (no identity features at all), commit, code_unit (file), pull_request, issue.
Edges (all with a timestamp in seconds): developer-authored->commit, commit-modifies->code_unit,
developer-opened->pull_request, developer-reviewed->pull_request, pull_request-contains->commit,
pull_request-closes->issue, code_unit-depends_on->code_unit (importer -> imported),
developer-coedits->developer (both directions, same file within 30 days).

Only counted commits become nodes: substantive and written by a team member, exactly the commits
FairShare-Lite scores (include_flagged=True keeps flagged ones too, for ablations). Features are
plain numbers; counts use sign(x)*log1p(|x|). The graph is held as numpy arrays so it can be built,
tested and saved without torch; to_heterodata() converts it to a PyTorch Geometric HeteroData.
Reviews or pull requests that refer to something unknown are skipped and listed in graph.warnings.
"""
import json
import re
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from fairshare_ml.cleaning.extended import extract_extended_features
from fairshare_ml.cleaning.features import file_kind
from fairshare_ml.cleaning.read_commits import FILE_CHANGE_COLUMNS, read_commits, read_file_changes
from fairshare_ml.cleaning.reach import import_graph, reach_by_file
from fairshare_ml.cleaning.syntax import language_for
from fairshare_ml.early_warning.snapshots import iter_weekly_checkouts
from fairshare_ml.inference import _check_request, _normalise
from fairshare_ml.scoring.review import check_reviews, coedit_pairs, counted_reviews

NODE_TYPES = ("developer", "commit", "code_unit", "pull_request", "issue")
EDGE_TYPES = (
    ("developer", "authored", "commit"),
    ("commit", "modifies", "code_unit"),
    ("developer", "opened", "pull_request"),
    ("developer", "reviewed", "pull_request"),
    ("pull_request", "contains", "commit"),
    ("pull_request", "closes", "issue"),
    ("code_unit", "depends_on", "code_unit"),
    ("developer", "coedits", "developer"),
)
EDGE_ATTRS = {
    ("commit", "modifies", "code_unit"): ["log_lines_added", "log_lines_deleted"],
    ("developer", "reviewed", "pull_request"): ["comments"],
}
COMMIT_COUNTS = [
    "code_lines", "test_lines", "doc_lines", "surviving_code", "surviving_test", "surviving_doc",
    "duplicate_lines", "complexity_delta", "tree_edit_size", "new_functions", "new_branches",
    "new_loops", "new_classes", "new_test_functions", "new_assertions", "new_comments", "reach",
]
COMMIT_FEATURES = COMMIT_COUNTS + ["survival"]
LANGUAGES = ["python", "java", "javascript", "other_language"]
CODE_UNIT_FEATURES = LANGUAGES + ["size_bucket", "is_test", "log_dependants", "log_dependencies", "exists_at_head"]
PR_FEATURES = ["log_size", "review_rounds", "merged", "log_hours_to_merge", "n_reviews", "is_open"]
ISSUE_LABELS = ["bug", "feature", "documentation", "other_label"]
ISSUE_FEATURES = ISSUE_LABELS + ["log_days_open", "closed"]
NODE_FEATURES = {
    "developer": ["constant"], "commit": COMMIT_FEATURES, "code_unit": CODE_UNIT_FEATURES,
    "pull_request": PR_FEATURES, "issue": ISSUE_FEATURES,
}


def _slog(x):
    """sign(x) * log1p(|x|), for counts that may be negative."""
    x = np.asarray(x, dtype=np.float64)
    return np.sign(x) * np.log1p(np.abs(x))


def _time(value) -> datetime | None:
    """ISO text or datetime -> timezone-aware datetime (naive means UTC); None stays None."""
    if value is None:
        return None
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _epoch(value: datetime) -> int:
    return int(value.timestamp())


def _week(date: datetime, start: datetime) -> int:
    """1-based week number counted from the first commit (the same weeks as replay_weekly)."""
    return max((date - start) // timedelta(days=7), 0) + 1


@dataclass
class RepoGraph:
    """A typed temporal graph as numpy arrays (see the module docstring)."""

    team_id: str
    as_of: str
    week: int | None
    node_ids: dict = field(default_factory=dict)       # type -> [id text]
    x: dict = field(default_factory=dict)              # type -> float32 (n, f)
    x_names: dict = field(default_factory=lambda: {k: list(v) for k, v in NODE_FEATURES.items()})  # type -> [feature name]
    node_week: dict = field(default_factory=dict)      # type -> int64 (n,) week of the node (0 = none)
    semantic: np.ndarray | None = None                 # commits x d code-change vectors (or (n, 0))
    edge_index: dict = field(default_factory=dict)     # (src, rel, dst) -> int64 (2, E)
    edge_attr: dict = field(default_factory=dict)      # edge type -> float32 (E, k)
    edge_attr_names: dict = field(default_factory=dict)
    edge_time: dict = field(default_factory=dict)      # edge type -> int64 (E,) seconds
    warnings: list = field(default_factory=list)

    def num_nodes(self, node_type: str) -> int:
        return len(self.node_ids[node_type])

    def num_edges(self, edge_type: tuple) -> int:
        return self.edge_index[edge_type].shape[1]

    # ----------------------------------------------------------------------------- saving

    def to_heterodata(self):
        """The same graph as a torch_geometric HeteroData (needs torch and torch_geometric)."""
        import torch
        from torch_geometric.data import HeteroData

        data = HeteroData()
        data.team_id, data.as_of, data.week_number, data.warnings = self.team_id, self.as_of, self.week, self.warnings
        for node_type in NODE_TYPES:
            data[node_type].x = torch.from_numpy(self.x[node_type])
            data[node_type].week = torch.from_numpy(self.node_week[node_type])
            data[node_type].node_id = self.node_ids[node_type]
            data[node_type].x_names = self.x_names[node_type]
        data["commit"].semantic = torch.from_numpy(self.semantic)
        for edge_type in EDGE_TYPES:
            store = data[edge_type]
            store.edge_index = torch.from_numpy(self.edge_index[edge_type])
            store.edge_time = torch.from_numpy(self.edge_time[edge_type])
            if edge_type in self.edge_attr:
                store.edge_attr = torch.from_numpy(self.edge_attr[edge_type])
        return data

    def save(self, path) -> Path:
        """Write to `path`: '.pt' saves a HeteroData (needs torch), '.npz' needs only numpy."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".pt":
            import torch
            torch.save(self.to_heterodata(), path)
        elif path.suffix == ".npz":
            arrays = {"semantic": self.semantic}
            for t in NODE_TYPES:
                arrays[f"x/{t}"], arrays[f"week/{t}"] = self.x[t], self.node_week[t]
            for e in EDGE_TYPES:
                key = "|".join(e)
                arrays[f"edge_index/{key}"], arrays[f"edge_time/{key}"] = self.edge_index[e], self.edge_time[e]
                if e in self.edge_attr:
                    arrays[f"edge_attr/{key}"] = self.edge_attr[e]
            meta = {"team_id": self.team_id, "as_of": self.as_of, "week": self.week, "node_ids": self.node_ids,
                    "x_names": self.x_names, "edge_attr_names": {"|".join(k): v for k, v in self.edge_attr_names.items()},
                    "warnings": self.warnings}
            np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)
        else:
            raise ValueError("use a .pt or .npz file name")
        return path

    @classmethod
    def load_npz(cls, path) -> "RepoGraph":
        """Read a graph written by save('...npz')."""
        with np.load(path, allow_pickle=False) as files:
            meta = json.loads(str(files["meta"]))
            graph = cls(meta["team_id"], meta["as_of"], meta["week"], node_ids=meta["node_ids"],
                        x_names=meta["x_names"], warnings=meta["warnings"], semantic=files["semantic"])
            for t in NODE_TYPES:
                graph.x[t], graph.node_week[t] = files[f"x/{t}"], files[f"week/{t}"]
            for e in EDGE_TYPES:
                key = "|".join(e)
                graph.edge_index[e], graph.edge_time[e] = files[f"edge_index/{key}"], files[f"edge_time/{key}"]
                if f"edge_attr/{key}" in files:
                    graph.edge_attr[e] = files[f"edge_attr/{key}"]
                    graph.edge_attr_names[e] = meta["edge_attr_names"][key]
        return graph


# ------------------------------------------------------------------------------ input checks

def _check_lists(request: dict) -> None:
    """Raise ValueError for malformed optional lists (reviews, pull_requests, issues)."""
    if request.get("reviews") is not None:
        check_reviews(request["reviews"])
    for name, keys in (("pull_requests", ("number", "author", "opened_at")), ("issues", ("number", "author", "opened_at"))):
        items = request.get(name)
        if items is None:
            continue
        if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
            raise ValueError(f"'{name}' must be a list of objects")
        for item in items:
            missing = [k for k in keys if k not in item]
            if missing or not isinstance(item["number"], int) or isinstance(item["number"], bool):
                raise ValueError(f"every entry of '{name}' needs int 'number' and {', '.join(keys[1:])}")
            try:
                _time(item["opened_at"])
                _time(item.get("merged_at") or item.get("closed_at"))
            except (ValueError, TypeError, AttributeError) as error:
                raise ValueError(f"'{name}' #{item['number']} has a time that is not ISO 8601") from error


# ----------------------------------------------------------------------------------- building

def _file_sizes(repo_path: str) -> dict:
    """{path: size in bytes} of every file at HEAD."""
    raw = subprocess.run(["git", "-C", repo_path, "-c", "core.quotepath=false", "ls-tree", "-r", "-l", "-z", "HEAD"],
                         capture_output=True).stdout.decode("utf-8", "replace")
    sizes = {}
    for entry in raw.split("\x00"):
        match = re.match(r"\d+ \w+ \w+\s+(\d+|-)\t(.+)$", entry)
        if match and match.group(1) != "-":
            sizes[match.group(2)] = int(match.group(1))
    return sizes


def _empty_edges(graph: RepoGraph) -> None:
    for e in EDGE_TYPES:
        graph.edge_index[e] = np.zeros((2, 0), dtype=np.int64)
        graph.edge_time[e] = np.zeros(0, dtype=np.int64)


def _set_edges(graph: RepoGraph, edge_type: tuple, rows: list, attrs: list | None = None) -> None:
    """rows: [(src index, dst index, time)]; attrs: [[values]] per row for types in EDGE_ATTRS."""
    if rows:
        graph.edge_index[edge_type] = np.array([[r[0] for r in rows], [r[1] for r in rows]], dtype=np.int64)
        graph.edge_time[edge_type] = np.array([r[2] for r in rows], dtype=np.int64)
    if edge_type in EDGE_ATTRS:
        width = len(EDGE_ATTRS[edge_type])
        graph.edge_attr[edge_type] = np.array(attrs or [], dtype=np.float32).reshape(len(rows), width)
        graph.edge_attr_names[edge_type] = EDGE_ATTRS[edge_type]


def build_graph(
    request: dict,
    embeddings: dict | None = None,
    as_of: datetime | None = None,
    include_flagged: bool = False,
    week: int | None = None,
    _repo_path: str | None = None,
) -> RepoGraph:
    """
    The graph of one repository (see the module docstring for the request format).

    embeddings      - optional {commit hash: vector} code-change vectors, stored in graph.semantic
    as_of           - ignore reviews, pull requests and issues that happened after this time, and
                      treat later merges/closes as not yet happened (default: no cutoff; the graph's
                      as_of text then shows the last commit's date)
    include_flagged - also add commits the hygiene filter flagged (for ablations)
    week            - week number to store on the graph (build_weekly_graphs sets it)
    Raises ValueError for a malformed request, like analyze_repository.
    """
    _check_request(request)
    _check_lists(request)
    repo = _repo_path or request["repo_path"]
    members = request["members"]
    member_ids = [m["member_id"] for m in members]
    email_to_member = {_normalise(e): m["member_id"] for m in members for e in m["emails"]}

    commits = read_commits(repo)
    dates = {c["hash"]: c["author_date"] for c in commits}
    start = commits[0]["author_date"] if commits else None
    limit = _time(as_of) if as_of is not None else None  # no cutoff unless asked for
    snapshot = limit or (commits[-1]["author_date"] if commits else None)
    warnings: list[str] = []

    features = extract_extended_features(repo, commits)
    if len(features):
        features["member_id"] = features["author_email"].map(_normalise).map(email_to_member)
        keep = features["member_id"].notna()
        if not include_flagged:
            keep &= features["flag"] == "substantive"
        counted = features[keep].reset_index(drop=True)
    else:
        counted = features.assign(member_id=[])
    file_changes = pd.DataFrame(read_file_changes(repo), columns=FILE_CHANGE_COLUMNS) if commits else pd.DataFrame(columns=FILE_CHANGE_COLUMNS)
    file_changes["path"] = file_changes["path"].str.replace("\\", "/", regex=False)

    graph = RepoGraph(request["team_id"], snapshot.isoformat() if snapshot else "", week)
    _empty_edges(graph)

    # developers: nothing about who they are
    dev_index = {m: i for i, m in enumerate(member_ids)}
    graph.node_ids["developer"] = member_ids
    graph.x["developer"] = np.ones((len(member_ids), 1), dtype=np.float32)
    graph.node_week["developer"] = np.zeros(len(member_ids), dtype=np.int64)

    # commits (oldest first, as in the history)
    hashes = counted["hash"].tolist()
    commit_index = {h: i for i, h in enumerate(hashes)}
    graph.node_ids["commit"] = hashes
    numbers = counted[COMMIT_COUNTS].to_numpy(dtype=np.float64) if len(counted) else np.zeros((0, len(COMMIT_COUNTS)))
    survival = counted["survival"].to_numpy(dtype=np.float64).reshape(-1, 1) if len(counted) else np.zeros((0, 1))
    graph.x["commit"] = np.hstack([_slog(numbers), survival]).astype(np.float32)
    graph.node_week["commit"] = np.array([_week(dates[h], start) for h in hashes], dtype=np.int64)
    dim = len(next(iter(embeddings.values()))) if embeddings else 0
    graph.semantic = np.array([np.asarray(embeddings.get(h, np.zeros(dim))) for h in hashes] if dim else np.zeros((len(hashes), 0)),
                              dtype=np.float32).reshape(len(hashes), dim)
    _set_edges(graph, ("developer", "authored", "commit"),
               [(dev_index[m], commit_index[h], _epoch(dates[h])) for h, m in zip(hashes, counted["member_id"])])

    # code units: files touched by counted commits plus files in the import graph
    imports = import_graph(repo) if commits else {}
    reach = reach_by_file(imports)
    touched = file_changes[file_changes["hash"].isin(commit_index)]
    paths = sorted({p for p in set(touched["path"]) | set(imports) if file_kind(p) != "generated"})
    unit_index = {p: i for i, p in enumerate(paths)}
    sizes = _file_sizes(repo) if commits else {}
    dependencies = {p: len(imports.get(p, ())) for p in paths}
    rows = []
    for path in paths:
        language = language_for(path)
        language = language if language in ("python", "java") else ("javascript" if language else "other_language")
        rows.append([float(language == name) for name in LANGUAGES] + [
            float(np.floor(np.log2(sizes.get(path, 0) + 1))), float(file_kind(path) == "test"),
            float(np.log1p(reach.get(path, 0))), float(np.log1p(dependencies[path])), float(path in sizes)])
    graph.node_ids["code_unit"] = paths
    graph.x["code_unit"] = np.array(rows, dtype=np.float32).reshape(len(paths), len(CODE_UNIT_FEATURES))
    graph.node_week["code_unit"] = np.zeros(len(paths), dtype=np.int64)

    modifies, attrs = [], []
    for (h, path), group in touched.groupby(["hash", "path"], sort=False):
        if path in unit_index:
            modifies.append((commit_index[h], unit_index[path], _epoch(dates[h])))
            attrs.append([float(np.log1p(group["lines_added"].sum())), float(np.log1p(group["lines_deleted"].sum()))])
    _set_edges(graph, ("commit", "modifies", "code_unit"), modifies, attrs)
    snapshot_time = _epoch(snapshot) if snapshot else 0
    _set_edges(graph, ("code_unit", "depends_on", "code_unit"),
               [(unit_index[a], unit_index[b], snapshot_time) for a in paths for b in sorted(imports.get(a, ())) if b in unit_index])

    # people who worked on the same file within 30 days
    pairs = coedit_pairs(counted, file_changes, dates)
    both = [(dev_index[a], dev_index[b], _epoch(d)) for a, b, _, d in pairs]
    both += [(b, a, t) for a, b, t in both]
    _set_edges(graph, ("developer", "coedits", "developer"), both)

    # pull requests and issues from GitHub
    _add_github(graph, request, member_ids, dev_index, commit_index, dates, start, limit, snapshot, warnings)
    graph.warnings = warnings
    return graph


def _add_github(graph, request, member_ids, dev_index, commit_index, dates, start, limit, snapshot, warnings) -> None:
    """Pull request, issue and review nodes and edges (all empty if the request has none)."""
    def happened(value):
        time = _time(value)
        return time is not None and (limit is None or time <= limit)

    prs = sorted((p for p in request.get("pull_requests") or [] if happened(p["opened_at"])), key=lambda p: p["number"])
    issues = sorted((i for i in request.get("issues") or [] if happened(i["opened_at"])), key=lambda i: i["number"])
    pr_index = {p["number"]: i for i, p in enumerate(prs)}
    issue_index = {i["number"]: k for k, i in enumerate(issues)}

    reviews = counted_reviews(request.get("reviews") or [], member_ids)
    kept = []
    for review in reviews:
        if review["pr"] not in pr_index:
            warnings.append(f"review of unknown pull request {review['pr']} ignored")
        elif happened(review["submitted_at"]) if review.get("submitted_at") else True:
            kept.append(review)
    review_count = {}
    for review in kept:
        review_count[review["pr"]] = review_count.get(review["pr"], 0) + 1

    rows, opened, contains, closes = [], [], [], []
    for number, pr in ((p["number"], p) for p in prs):
        merged_at = _time(pr.get("merged_at"))
        merged = merged_at is not None and happened(merged_at)
        opened_at = _time(pr["opened_at"])
        hours = (merged_at - opened_at).total_seconds() / 3600 if merged else 0.0
        rows.append([float(np.log1p(pr.get("additions", 0) + pr.get("deletions", 0))), float(pr.get("review_rounds", 0)),
                     float(merged), float(np.log1p(max(hours, 0))), float(review_count.get(number, 0)), float(not merged and pr.get("state") != "closed")])
        i = pr_index[number]
        if pr["author"] in dev_index:
            opened.append((dev_index[pr["author"]], i, _epoch(opened_at)))
        for sha in pr.get("commits", []):
            match = next((h for h in commit_index if h == sha or (len(sha) >= 7 and h.startswith(sha))), None)
            if match is not None:
                contains.append((i, commit_index[match], _epoch(dates[match])))
        for issue_number in pr.get("closes", []):
            if issue_number in issue_index:
                closes.append((i, issue_index[issue_number], _epoch(merged_at or opened_at)))
    graph.node_ids["pull_request"] = [str(p["number"]) for p in prs]
    graph.x["pull_request"] = np.array(rows, dtype=np.float32).reshape(len(prs), len(PR_FEATURES))
    graph.node_week["pull_request"] = np.array([_week(_time(p["opened_at"]), start) for p in prs], dtype=np.int64)

    issue_rows = []
    for issue in issues:
        text = " ".join(issue.get("labels", [])).lower()
        label = "bug" if re.search(r"bug|fix|defect", text) else "feature" if re.search(r"feature|enhance", text) else \
            "documentation" if "doc" in text else "other_label"
        opened_at, closed_at = _time(issue["opened_at"]), _time(issue.get("closed_at"))
        closed = closed_at is not None and happened(closed_at)
        days = ((closed_at if closed else snapshot or opened_at) - opened_at).total_seconds() / 86400
        issue_rows.append([float(label == name) for name in ISSUE_LABELS] + [float(np.log1p(max(days, 0))), float(closed)])
    graph.node_ids["issue"] = [str(i["number"]) for i in issues]
    graph.x["issue"] = np.array(issue_rows, dtype=np.float32).reshape(len(issues), len(ISSUE_FEATURES))
    graph.node_week["issue"] = np.array([_week(_time(i["opened_at"]), start) for i in issues], dtype=np.int64)

    reviewed, attrs = [], []
    for review in kept:
        pr = prs[pr_index[review["pr"]]]
        when = _time(review.get("submitted_at")) or _time(pr["opened_at"])
        reviewed.append((dev_index[review["reviewer"]], pr_index[review["pr"]], _epoch(when)))
        attrs.append([float(review["comments"])])
    _set_edges(graph, ("developer", "opened", "pull_request"), opened)
    _set_edges(graph, ("developer", "reviewed", "pull_request"), reviewed, attrs)
    _set_edges(graph, ("pull_request", "contains", "commit"), contains)
    _set_edges(graph, ("pull_request", "closes", "issue"), closes)


def build_weekly_graphs(request: dict, embeddings: dict | None = None, include_flagged: bool = False) -> list[RepoGraph]:
    """
    One graph per week of history (week 1 = first 7 days), each built only from what existed at
    the end of that week: the repository is checked out at the week's last commit, and reviews,
    pull requests and issues after that moment are dropped or treated as not yet happened.
    """
    _check_request(request)
    _check_lists(request)
    commits = read_commits(request["repo_path"])
    if not commits:
        return []
    start = commits[0]["author_date"]
    graphs = []
    for week, _, clone in iter_weekly_checkouts(request["repo_path"]):
        graphs.append(build_graph(request, embeddings, as_of=start + timedelta(days=7 * week),
                                  include_flagged=include_flagged, week=week, _repo_path=clone))
    return graphs


def write_graphs(request: dict, out_dir, fmt: str = "auto", embeddings: dict | None = None) -> list[Path]:
    """
    Save the whole-repository graph as repo.<fmt> and each week as week_<n>.<fmt> in out_dir.
    fmt is 'pt' (HeteroData, needs torch_geometric), 'npz' (numpy only) or 'auto' (pt if
    available). Returns the written paths, repo first.
    """
    if fmt == "auto":
        try:
            import torch_geometric  # noqa: F401
            fmt = "pt"
        except Exception:  # not installed, or installed but broken (for example a missing DLL)
            fmt = "npz"
    out_dir = Path(out_dir)
    paths = [build_graph(request, embeddings).save(out_dir / f"repo.{fmt}")]
    for graph in build_weekly_graphs(request, embeddings):
        paths.append(graph.save(out_dir / f"week_{graph.week}.{fmt}"))
    return paths
