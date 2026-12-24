"""
Authorship-consistency check (Tier 3, optional, P2).

Idea (Caliskan-Islam et al., 2015): syntax-tree features carry a per-author style signal.
For each function in the final code we know who wrote it (git blame). We train a random
forest to predict the author from syntax-tree features, using cross-validation so a function
is never predicted by a model that saw it. A function whose blamed author gets a low
probability while another member gets a high one is listed as 'inconsistent'.

This is a prompt for a human to look, NOT proof of copying or ghost-writing. It is
unreliable for short functions, small samples and beginners who share a style, and it
cannot tell AI-written code from human code. Teams with fewer than MIN_PER_AUTHOR functions
per author are skipped ('insufficient_data').
"""
from collections import Counter, defaultdict

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

from fairshare_ml.cleaning.features import _blame_lines, _text_files
from fairshare_ml.cleaning.hygiene import is_generated_path
from fairshare_ml.cleaning.syntax import MIN_NODES, _parser, FUNCTION_TYPES, language_for

MIN_PER_AUTHOR = 8
MIN_AUTHORS = 2
LOW_OWN, HIGH_OTHER = 0.15, 0.60


def node_features(node) -> dict:
    """Syntax features of one function node: relative frequency of each node type, depth, size."""
    counts, depth_max, total = Counter(), 0, 0
    stack = [(node, 1)]
    while stack:
        cur, depth = stack.pop()
        if not cur.is_named or "comment" in cur.type:
            continue
        counts[cur.type] += 1
        total += 1
        depth_max = max(depth_max, depth)
        stack.extend((child, depth + 1) for child in cur.children)
    feats = {f"t:{k}": v / total for k, v in counts.items()}
    feats["depth"], feats["size"] = float(depth_max), float(total)
    return feats


def functions_with_owner(repo_path: str, email_of: dict) -> list[dict]:
    """
    Every function (>= MIN_NODES syntax nodes) at HEAD with its features and owner.

    email_of maps a commit hash to the author's email (lower-case). The owner is the author of
    most of the function's lines. Returns dicts: path, start, owner, features.
    """
    rows = []
    for path in _text_files(repo_path):
        language = language_for(path)
        if language is None or is_generated_path(path):
            continue
        blamed = _blame_lines(repo_path, path)
        if not blamed:
            continue
        data = "\n".join(text for _, text in blamed).encode("utf-8")
        stack = [_parser(language).parse(data).root_node]
        while stack:
            node = stack.pop()
            if node.type in FUNCTION_TYPES[language] and not node.has_error:
                feats = node_features(node)
                if feats["size"] >= MIN_NODES:
                    lines = blamed[node.start_point[0]: node.end_point[0] + 1]
                    owner = Counter(email_of.get(sha, "?") for sha, _ in lines).most_common(1)[0][0]
                    rows.append({"path": path, "start": node.start_point[0] + 1, "owner": owner, "features": feats})
                continue  # nested functions belong to the outer one
            stack.extend(node.children)
    return rows


def check_authorship(rows: list[dict], seed: int = 0) -> dict:
    """
    rows: output of functions_with_owner (owners = member ids; drop unmapped ones first).

    Returns {"status": "ok" | "insufficient_data", "accuracy": float, "inconsistent": [...]}.
    'accuracy' is cross-validated author-prediction accuracy: if it is near chance the style
    signal is weak and the inconsistent list should be ignored. Each entry of 'inconsistent':
    path, start, owner, predicted, p_owner, p_predicted.
    """
    per_author = Counter(r["owner"] for r in rows)
    keep = {a for a, n in per_author.items() if n >= MIN_PER_AUTHOR}
    rows = [r for r in rows if r["owner"] in keep]
    if len(keep) < MIN_AUTHORS:
        return {"status": "insufficient_data", "accuracy": 0.0, "inconsistent": []}

    names = sorted({k for r in rows for k in r["features"]})
    X = np.array([[r["features"].get(k, 0.0) for k in names] for r in rows])
    authors = sorted(keep)
    y = np.array([authors.index(r["owner"]) for r in rows])

    folds = min(5, min(Counter(y).values()))
    proba = np.zeros((len(rows), len(authors)))
    for train, test in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        forest = RandomForestClassifier(n_estimators=200, random_state=seed, class_weight="balanced")
        forest.fit(X[train], y[train])
        proba[np.ix_(test, forest.classes_)] = forest.predict_proba(X[test])

    out = []
    for i, r in enumerate(rows):
        own, guess = proba[i, y[i]], int(proba[i].argmax())
        if guess != y[i] and own < LOW_OWN and proba[i, guess] >= HIGH_OTHER:
            out.append({"path": r["path"], "start": r["start"], "owner": r["owner"],
                        "predicted": authors[guess], "p_owner": float(own), "p_predicted": float(proba[i, guess])})
    return {"status": "ok", "accuracy": float((proba.argmax(1) == y).mean()), "inconsistent": out}
