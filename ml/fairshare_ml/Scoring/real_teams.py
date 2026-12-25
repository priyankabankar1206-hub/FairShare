"""
Real student teams: turn a repository and peer ratings into training data, fine-tune, and check evidence.

A rated team is a folder with graph.npz and peer.json (see evaluation.load_rated_teams). Use pseudonyms as
member_id (m_1, m_2, ...): the graph stores member ids and file paths, never names or e-mails. Only use
data from teams that have consented, and keep the folder out of git.

Ratings CSV, either of
    rater,ratee,score      every member rates the others; self-ratings are ignored
    member_id,score        one final score per member
"""
import csv
import json
from pathlib import Path

import pandas as pd

from fairshare_ml.graph.graph_builder import build_graph
from fairshare_ml.scoring import evaluation as ev


def read_ratings(path, members: list) -> dict:
    """{member_id: mean rating} in the order of `members`. ValueError with a clear message if unusable."""
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:  # -sig: Excel adds a byte-order mark
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} has no rows")
    columns = set(rows[0])
    if not ({"rater", "ratee", "score"} <= columns or {"member_id", "score"} <= columns):
        raise ValueError(f"{path} needs the columns rater,ratee,score or member_id,score")
    who = "ratee" if "ratee" in columns else "member_id"
    scores: dict = {m: [] for m in members}
    for line, row in enumerate(rows, 2):
        for column in ("rater", who):
            if column in columns and row[column].strip() not in scores:
                raise ValueError(f"{path} line {line}: unknown member {row[column]!r}")
        if who == "ratee" and row["rater"].strip() == row["ratee"].strip():
            continue
        value = float(row["score"])
        if not 0 <= value < float("inf"):
            raise ValueError(f"{path} line {line}: score must be 0 or more")
        scores[row[who].strip()].append(value)
    unrated = [m for m, found in scores.items() if not found]
    if unrated:
        raise ValueError(f"{path}: no rating for {unrated}")
    means = {m: sum(found) / len(found) for m, found in scores.items()}
    if sum(means.values()) <= 0:
        raise ValueError(f"{path}: all ratings are 0")
    return means


def make_rated_team(request: dict, ratings_csv, out_dir, encoder: str | None = None) -> Path:
    """Write <out_dir>/<team_id>/graph.npz and peer.json for one team (request: contract.AnalyzeRequest)."""
    ratings = read_ratings(ratings_csv, [m["member_id"] for m in request["members"]])
    folder = Path(out_dir) / str(request["team_id"])
    embeddings = None
    if encoder:
        from fairshare_ml.encoder.embeddings import embed_for_request, make_encoder
        embeddings = embed_for_request(request, make_encoder(encoder), folder / "cache")
    graph = build_graph(request, embeddings=embeddings)
    folder.mkdir(parents=True, exist_ok=True)
    graph.save(folder / "graph.npz")
    (folder / "peer.json").write_text(json.dumps(ratings, indent=1), encoding="utf-8")
    return folder


def finetune_and_save(model_dir, teams_dir, out_dir, epochs: int = 20, lr: float = 1e-4, seed: int = 0) -> int:
    """
    Fine-tune on ALL rated teams and save as a new model in out_dir. Returns the number of teams.
    Measure its quality with leave-one-team-out, never on these same teams.
    """
    from fairshare_ml.scoring.net import load_model, save_model
    teams = ev.load_rated_teams(teams_dir)
    if len(teams) < 3:
        raise ValueError(f"need at least 3 rated teams, found {len(teams)}")
    config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    extra = {k: v for k, v in config.items() if k not in ("net", "model_type")}
    extra.update(model_version=Path(out_dir).name, fine_tuned_from=config.get("model_version"),
                 n_real_teams=len(teams))
    save_model(ev.fine_tune(load_model(model_dir), teams, epochs, lr, seed), out_dir, extra)
    return len(teams)


def check_evidence(model_dir, corpus_dir, methods=("attention", "explainer"), k: int = 3,
                   max_teams: int | None = None, log=print) -> pd.DataFrame:
    """
    For test teams the model has not trained on: does removing a member's k highest ranked items move
    the share more than removing k random ones? One row per team, member and method. Members with k
    items or fewer are skipped (removing everything makes top and random the same).
    """
    from fairshare_ml.explain.model_importance import fidelity, model_importance
    from fairshare_ml.scoring.net import load_model
    from fairshare_ml.scoring.training import corpus_folders
    model = load_model(model_dir)
    folders = ev.held_out(corpus_folders(corpus_dir), corpus_dir, [model_dir])[:max_teams]
    rows = []
    for index, folder in enumerate(folders, 1):
        graph = ev.load_example(folder)["base"]
        for member in graph.node_ids["developer"]:
            for method in methods:
                importance = model_importance(model, graph, member, method)
                if len(importance) <= k:
                    continue
                found = fidelity(model, graph, member, importance, k=k)
                rows.append({"team": folder.name, "member": member, "method": method, "top": found["top"],
                             "random": found["random"], "gain": found["top"] - found["random"]})
        log(f"[{index}/{len(folders)}] {folder.name}")
    return pd.DataFrame(rows, columns=["team", "member", "method", "top", "random", "gain"])


def evidence_summary(rows: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    """gain = top minus random, averaged per team first; an interval above 0 means the ranking carries signal."""
    records = []
    for method, group in rows.groupby("method"):
        per_team = group.groupby("team")[["top", "random", "gain"]].mean()
        mean, low, high = ev.bootstrap_ci(per_team["gain"], n_boot)
        records.append({"method": method, "teams": len(per_team), "top": per_team["top"].mean(),
                        "random": per_team["random"].mean(), "gain": mean, "low": low, "high": high})
    return pd.DataFrame(records)
