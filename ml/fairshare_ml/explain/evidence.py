"""
Evidence for one score (section 5.9): the items that mattered most, a plain-language sentence for
each, and the small subgraph they sit in (developer, commits, files, pull requests, reviewers).

Ranking. Each item has an importance. Until FairShare-Net exists the importance of a commit is its
FairShare-Lite points. When the model exists, pass `importance` = {commit hash or "pr:<number>":
value} from attention weights or GNNExplainer and nothing else here changes. Reviews are listed only
when the caller supplies their importance, because Lite gives review no credit.

Text. Every sentence is built by code from the item's `facts`. A check refuses any sentence that
contains a number or commit id that is not in the facts. A language model may reword a sentence only
through verify.explain(), which applies the same check.
"""
import random
from typing import Callable, Mapping

import pandas as pd

from fairshare_ml.cleaning.extended import extract_extended_features
from fairshare_ml.cleaning.features import file_kind
from fairshare_ml.cleaning.read_commits import FILE_CHANGE_COLUMNS, read_commits, read_file_changes
from fairshare_ml.cleaning.reach import import_graph
from fairshare_ml.explain.verify import explain, is_faithful
from fairshare_ml.inference import _check_request, _normalise
from fairshare_ml.scoring.lite import commit_points

MAX_ITEMS = 5
SHORT = 7  # length of the commit id shown to people


def _n(count: int, word: str) -> str:
    """'1 function', '3 functions'."""
    return f"{int(count)} {word}" + ("" if count == 1 else "s")


def _join(parts: list[str]) -> str:
    """'a', 'a and b', 'a, b, and c'."""
    if len(parts) <= 2:
        return " and ".join(parts)
    return ", ".join(parts[:-1]) + ", and " + parts[-1]


def commit_item(row: pd.Series) -> dict:
    """
    The sentence and facts for one commit row of the extended feature table.

    Returns {"type": "commit", "commit": short id, "text": sentence, "facts": {...}} where facts
    holds exactly the numbers (and the id) that the sentence uses.
    """
    facts: dict = {"commit": row["hash"][:SHORT]}
    parts: list[str] = []

    def add(text: str, **values):
        parts.append(text)
        facts.update(values)

    if row["new_functions"] > 0:
        add(f"added {_n(row['new_functions'], 'function')}", new_functions=int(row["new_functions"]))
    elif row["code_lines"] > 0:
        add(f"added {_n(row['code_lines'], 'code line')}", code_lines=int(row["code_lines"]))
    if row["complexity_delta"] > 0:
        add(f"raised complexity by {int(row['complexity_delta'])}", complexity_delta=int(row["complexity_delta"]))
    if row["new_test_functions"] > 0:
        text = f"added {_n(row['new_test_functions'], 'test')}"
        values = {"new_test_functions": int(row["new_test_functions"])}
        if row["new_assertions"] > 0:
            text += f" with {_n(row['new_assertions'], 'assertion')}"
            values["new_assertions"] = int(row["new_assertions"])
        add(text, **values)
    elif row["test_lines"] > 0:
        add(f"added {_n(row['test_lines'], 'test line')}", test_lines=int(row["test_lines"]))
    if row["doc_lines"] > 0:
        add(f"added {_n(row['doc_lines'], 'documentation line')}", doc_lines=int(row["doc_lines"]))
    if not parts:
        parts.append("changed the code")

    if row["code_lines"] + row["test_lines"] + row["doc_lines"] > 0:
        percent = int(row["survival"] * 100 + 0.5)
        add(f"{percent}% of its lines survive", survival_percent=percent)
    if row["reach"] > 0:
        add(f"the files it changed are imported {_n(row['reach'], 'time')} elsewhere", reach=int(row["reach"]))

    text = f"Commit {facts['commit']} {_join(parts)}."
    _check(text, facts)
    return {"type": "commit", "commit": facts["commit"], "text": text, "facts": facts}


def review_item(review: Mapping) -> dict:
    """Sentence and facts for one review: {"pr", "comments", "state"} (state such as 'approved')."""
    facts = {"pr": int(review["pr"]), "comments": int(review["comments"]), "state": str(review["state"])}
    text = f"Reviewed pull request #{facts['pr']} ({_n(facts['comments'], 'comment')}, {facts['state']})."
    _check(text, facts)
    return {"type": "review", "pr": facts["pr"], "text": text, "facts": facts}


def _check(text: str, facts: Mapping) -> None:
    """Raise ValueError if a sentence uses a number or id that is not in its facts (a template bug)."""
    if not is_faithful(text, " ".join(str(v) for v in facts.values())):
        raise ValueError(f"sentence is not backed by its facts: {text!r} vs {dict(facts)!r}")


def rank_commits(rows: pd.DataFrame, importance: Mapping[str, float] | None = None) -> pd.DataFrame:
    """
    The member's commits, most important first (ties keep history order). Importance is
    importance[hash] when given (commits missing from it count 0), otherwise the Lite points.
    Commits with importance 0 are left out.
    """
    if importance is None:
        scored = commit_points(rows)["points"]
    else:
        scored = rows["hash"].map(importance).fillna(0.0)
    ranked = rows.assign(_importance=scored.astype(float)).query("_importance > 0")
    return ranked.sort_values("_importance", ascending=False, kind="stable")


def member_evidence(
    member_id: str,
    rows: pd.DataFrame,
    file_changes: pd.DataFrame | None = None,
    graph: Mapping[str, set] | None = None,
    reviews: list[Mapping] | None = None,
    importance: Mapping[str, float] | None = None,
    reword: Callable[[str], str] | None = None,
    max_items: int = MAX_ITEMS,
) -> dict:
    """
    Evidence for one member.

    rows         - this member's counted commits (extended features, one row per commit)
    file_changes - table with hash and path, to draw the files in the subgraph (optional)
    graph        - import_graph() result, to draw depends_on edges between those files (optional)
    reviews      - [{"pr", "comments", "state", "author" (member id), "importance"}] the member wrote
    importance   - model importance per commit hash, see the module docstring
    reword       - optional text -> text function (a language model); checked by verify.explain

    Returns {"member_id", "score_source", "items": [...], "subgraph": {"nodes", "edges"}}. Each item
    has type, text, facts, importance and rank, and text_source ('template' or 'reworded').
    Shorter than max_items when the member has less evidence.
    """
    candidates = []
    for _, row in rank_commits(rows, importance).iterrows():
        item = commit_item(row)
        item["importance"], item["_hash"] = float(row["_importance"]), row["hash"]
        candidates.append(item)
    for review in reviews or []:
        if float(review.get("importance", 0)) > 0:
            item = review_item(review)
            item["importance"], item["_review"] = float(review["importance"]), review
            candidates.append(item)
    candidates.sort(key=lambda item: -item["importance"])
    items = candidates[:max_items]

    nodes: dict = {f"dev:{member_id}": {"id": f"dev:{member_id}", "type": "developer"}}
    edges: list = []
    for rank, item in enumerate(items, start=1):
        result = explain(item["text"], reword)
        item["text"], item["text_source"], item["rank"] = result["text"], result["source"], rank
        if item["type"] == "commit":
            node = f"commit:{item['commit']}"
            nodes[node] = {"id": node, "type": "commit", "importance": item["importance"]}
            edges.append({"source": f"dev:{member_id}", "target": node, "type": "authored"})
            if file_changes is not None:
                for path in sorted(set(file_changes.loc[file_changes["hash"] == item["_hash"], "path"])):
                    if file_kind(path) == "generated":
                        continue
                    nodes.setdefault(f"file:{path}", {"id": f"file:{path}", "type": "file"})
                    edges.append({"source": node, "target": f"file:{path}", "type": "modifies"})
        else:
            pr = f"pr:{item['pr']}"
            author = item["_review"].get("author")
            nodes[pr] = {"id": pr, "type": "pull_request", "importance": item["importance"]}
            edges.append({"source": f"dev:{member_id}", "target": pr, "type": "reviewed",
                          "comments": item["facts"]["comments"]})
            if author is not None:
                nodes.setdefault(f"dev:{author}", {"id": f"dev:{author}", "type": "developer"})
                edges.append({"source": f"dev:{author}", "target": pr, "type": "opened"})
    if graph is not None:
        files = {n["id"][5:] for n in nodes.values() if n["type"] == "file"}
        edges += [
            {"source": f"file:{a}", "target": f"file:{b}", "type": "depends_on"}
            for a in sorted(files) for b in sorted(graph.get(a, set()) & files)
        ]
    for item in items:
        item.pop("_hash", None), item.pop("_review", None)
    return {
        "member_id": member_id,
        "score_source": "lite_points" if importance is None else "model",
        "items": items,
        "subgraph": {"nodes": list(nodes.values()), "edges": edges},
    }


def repository_evidence(
    request: dict,
    importance: Mapping[str, float] | None = None,
    reviews: Mapping[str, list] | None = None,
    reword: Callable[[str], str] | None = None,
    max_items: int = MAX_ITEMS,
) -> dict[str, dict]:
    """
    Evidence for every member of a request (the same request analyze_repository takes).

    reviews - {member_id: [review dicts as in member_evidence]} (optional)
    Returns {member_id: member_evidence(...)}, members in request order. Only substantive,
    mapped commits are used, as in analyze_repository.
    """
    _check_request(request)
    repo = request["repo_path"]
    email_to_member = {_normalise(e): m["member_id"] for m in request["members"] for e in m["emails"]}
    commits = read_commits(repo)
    features = extract_extended_features(repo, commits)
    if features.empty:
        return {m["member_id"]: member_evidence(m["member_id"], features.assign(member_id=[]), max_items=max_items)
                for m in request["members"]}
    features["member_id"] = features["author_email"].map(_normalise).map(email_to_member)
    counted = features[(features["flag"] == "substantive") & features["member_id"].notna()]
    file_changes = pd.DataFrame(read_file_changes(repo), columns=FILE_CHANGE_COLUMNS)
    graph = import_graph(repo)
    return {
        m["member_id"]: member_evidence(
            m["member_id"], counted[counted["member_id"] == m["member_id"]], file_changes, graph,
            (reviews or {}).get(m["member_id"]), importance, reword, max_items,
        )
        for m in request["members"]
    }


def review_sample(evidence: Mapping[str, dict], n: int = 20, seed: int = 0) -> list[str]:
    """n random evidence sentences for the human read-through required before release (5.9)."""
    sentences = [item["text"] for e in evidence.values() for item in e["items"]]
    return random.Random(seed).sample(sentences, min(n, len(sentences)))
