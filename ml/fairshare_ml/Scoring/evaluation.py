"""
Evaluation: gaming and genuine-work sensitivity tables, bootstrap intervals, leave-one-team-out.

    python run_evaluation.py data/corpus_test results/eval --model net=models/net-0.1 --baselines
    python run_evaluation.py data/real_teams results/loto --model net=models/net-0.1 --leave-one-team-out

The resampling unit of every interval is the TEAM (one corpus example), never a member or a transform,
because members of one team are not independent.

Baselines b1-b7 need repositories, so they are rebuilt from each simulated example's seed (mined
examples have no baselines). Models score the stored graphs.

A model is never tested on teams it was trained on: if the evaluated folder is the model's training
corpus, only its validation examples are used.
"""
import copy
import json
import random
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from fairshare_ml.scoring.training_data import _request, _t1_index_map, injection_for_margin, load_example

COLUMNS = ["team", "scorer", "test", "movement", "person_change", "met"]


# ------------------------------------------------------------------------------- statistics

def bootstrap_ci(values, n: int = 2000, level: float = 0.95, seed: int = 0) -> tuple:
    """(mean, low, high): percentile bootstrap of the mean. low/high are NaN with fewer than 2 values."""
    data = np.asarray([v for v in values if not np.isnan(v)], dtype=float)
    if len(data) == 0:
        return (float("nan"),) * 3
    if len(data) < 2:
        return float(data.mean()), float("nan"), float("nan")
    picks = np.random.default_rng(seed).integers(0, len(data), size=(n, len(data)))
    means = data[picks].mean(axis=1)
    tail = (1 - level) / 2
    return float(data.mean()), float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail))


# ---------------------------------------------------------------- measuring one example

def measure(team: str, scorer: str, shares: dict, meta: dict) -> list[dict]:
    """
    Rows (COLUMNS) for one scorer on one example. shares: {"base": vector, "T1".., "plus", "minus"}.

    movement      mean |share change| over all members (gaming tests)
    person_change change of the share of the gamer / the person with added or removed work
    met           plus / minus only: 1 if that change is at least the margin in the right direction
    """
    base = np.asarray(shares["base"], dtype=float)
    margin = meta.get("margin", 0.05)
    tests = [(name, person) for name, person in meta["transforms"].items()]
    tests += [(name, meta.get(f"person_{name}")) for name in ("plus", "minus")]
    rows = []
    for name, person in tests:
        if name not in shares or person is None:
            continue
        other = np.asarray(shares[name], dtype=float)
        change = float(other[person] - base[person])
        met = float("nan")
        if name in ("plus", "minus"):
            met = float((change if name == "plus" else -change) >= margin - 1e-9)
        rows.append({"team": team, "scorer": scorer, "test": name,
                     "movement": float(np.abs(other - base).mean()), "person_change": change, "met": met})
    return rows


def model_shares(model, example: dict) -> dict:
    """Shares of a trained model on every graph of a loaded example."""
    from fairshare_ml.scoring.net import score_graph
    graphs = {"base": example["base"], "plus": example["plus"], "minus": example["minus"],
              **{name: graph for name, (graph, _) in example["gamed"].items()}}
    return {name: score_graph(model, graph)["share"] for name, graph in graphs.items() if graph is not None}


def baseline_shares(example: dict) -> dict:
    """
    {baseline: {graph name: shares}} for b1-b7 on a simulated example, rebuilt from its seed.
    ValueError if the rebuilt base repository differs from the stored graph (the simulator changed).
    """
    from fairshare_ml.benchmark.gaming import apply_transform, load_history
    from fairshare_ml.benchmark.injection import remove_real_work
    from fairshare_ml.benchmark.reposim import simulate, write_repo
    from fairshare_ml.cleaning.read_commits import read_commits
    from fairshare_ml.scoring.baseline_suite import compute_all

    meta = example["meta"]
    seed, weeks = meta["seed"], meta["weeks"]
    sim = simulate(meta["profiles"], seed, weeks=weeks, independent=True)
    result: dict = {}

    def add(name, request, graph):
        table = compute_all(request, graph)
        for column in table.columns:
            result.setdefault(column, {})[name] = table[column].tolist()

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        repo = str(write_repo(sim, tmp / "base"))
        stored = set(example["base"].node_ids["commit"])
        if not stored <= {c["hash"] for c in read_commits(repo)}:
            raise ValueError("the rebuilt repository differs from the stored graph; build the corpus again")
        add("base", _request(sim, repo, "base"), example["base"])
        original = load_history(repo)
        for name, (graph, person) in example["gamed"].items():
            gamed = str(apply_transform(repo, tmp / name, name, sim.people[person].email, seed=seed))
            index_map = _t1_index_map(original, load_history(gamed)) if name == "T1" else None
            add(name, _request(sim, gamed, name, index_map), graph)
        if example["plus"] is not None:
            plus = injection_for_margin(sim, meta["person_plus"], meta["margin"], seed)
            add("plus", _request(plus, str(write_repo(plus, tmp / "plus")), "plus"), example["plus"])
        if example["minus"] is not None:
            minus = remove_real_work(meta["profiles"], seed, meta["person_minus"], weeks=weeks, fraction=1.0)
            add("minus", _request(minus, str(write_repo(minus, tmp / "minus")), "minus"), example["minus"])
    return result


def held_out(folders: list, corpus_dir, model_dirs: list) -> list:
    """The folders none of the models trained on (all of them if the corpus is not a training corpus)."""
    corpus = Path(corpus_dir).resolve()
    keep = list(folders)
    for directory in model_dirs:
        config = json.loads((Path(directory) / "config.json").read_text())
        for corpus_key, val_key in (("corpus", "val_examples"), ("mined", "val_mined")):
            trained_on = config.get(corpus_key)
            if trained_on and Path(trained_on).resolve() == corpus:
                unseen = set(config.get(val_key) or [])
                keep = [f for f in keep if f.name in unseen]
    return keep


def evaluate_corpus(corpus_dir, models: dict | None = None, baselines: bool = False, log=print) -> pd.DataFrame:
    """
    One row per team, scorer and test. models: {label: model folder}. Baseline shares are cached in
    <example>/baselines.json, so an interrupted run continues where it stopped.
    """
    from fairshare_ml.scoring.training import corpus_folders
    models = models or {}
    folders = held_out(corpus_folders(corpus_dir), corpus_dir, list(models.values()))
    if not folders:
        raise ValueError(f"no examples in {corpus_dir} that every model has not been trained on")
    loaded = {}
    if models:
        from fairshare_ml.scoring.net import load_model
        loaded = {label: load_model(directory) for label, directory in models.items()}

    rows = []
    for index, folder in enumerate(folders, 1):
        example = load_example(folder)
        meta = example["meta"]
        for label, model in loaded.items():
            rows += measure(folder.name, label, model_shares(model, example), meta)
        if baselines and meta.get("kind") != "mined":
            cache = folder / "baselines.json"
            if cache.exists():
                computed = json.loads(cache.read_text())
            else:
                computed = baseline_shares(example)
                cache.write_text(json.dumps(computed))
            for label, shares in computed.items():
                rows += measure(folder.name, label, shares, meta)
        log(f"[{index}/{len(folders)}] {folder.name}")
    return pd.DataFrame(rows, columns=COLUMNS)


# ------------------------------------------------------------------------------- tables

def _summary(groups, columns: list, n_boot: int) -> pd.DataFrame:
    records = []
    for key, group in groups:
        record = dict(zip(["scorer", "test"], key), teams=group["team"].nunique())
        for column in columns:
            record[column], record[f"{column}_low"], record[f"{column}_high"] = bootstrap_ci(group[column], n_boot)
        records.append(record)
    return pd.DataFrame(records)


def gaming_table(rows: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    """Per scorer and transform (and 'all' = each team's mean over its transforms). Lower movement is better."""
    gamed = rows[~rows["test"].isin(["plus", "minus"])]
    overall = gamed.groupby(["team", "scorer"], as_index=False)[["movement", "person_change"]].mean().assign(test="all")
    both = pd.concat([gamed, overall], ignore_index=True)
    return _summary(both.groupby(["scorer", "test"]), ["movement", "person_change"], n_boot)


def genuine_table(rows: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    """Added work (plus) should raise a share, removed work (minus) lower it; met = share of teams reaching the margin."""
    real = rows[rows["test"].isin(["plus", "minus"])]
    return _summary(real.groupby(["scorer", "test"]), ["person_change", "met"], n_boot)


def paired_differences(rows: pd.DataFrame, reference: str, n_boot: int = 2000) -> pd.DataFrame:
    """scorer minus reference on the same teams; an interval that excludes 0 is a real difference."""
    per_team = rows.assign(kind=np.where(rows["test"].isin(["plus", "minus"]), rows["test"], "gaming"))
    per_team = per_team.groupby(["team", "scorer", "kind"], as_index=False)[["movement", "person_change"]].mean()
    records = []
    for kind, group in per_team.groupby("kind"):
        value = "movement" if kind == "gaming" else "person_change"
        wide = group.pivot(index="team", columns="scorer", values=value)
        if reference not in wide:
            continue
        for scorer in wide.columns.drop(reference):
            mean, low, high = bootstrap_ci((wide[scorer] - wide[reference]).dropna(), n_boot)
            records.append({"scorer": scorer, "reference": reference, "test": kind, "value": value,
                            "difference": mean, "low": low, "high": high})
    return pd.DataFrame(records)


def write_report(rows: pd.DataFrame, out_dir, reference: str | None = None, n_boot: int = 2000, note: str = "") -> Path:
    """rows.csv, gaming.csv, genuine.csv, differences.csv (with a reference) and report.md in out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out / "rows.csv", index=False)
    tables = {"gaming": gaming_table(rows, n_boot), "genuine": genuine_table(rows, n_boot)}
    if reference:
        tables["differences"] = paired_differences(rows, reference, n_boot)
    text = [f"# Evaluation\n\n{rows['team'].nunique()} teams. 95% bootstrap intervals over teams. {note}".rstrip()]
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
        cells = table.map(lambda v: f"{v:.3f}" if isinstance(v, float) else str(v))
        lines = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
        lines += ["| " + " | ".join(row) + " |" for row in cells.values]
        text.append(f"## {name}\n\n" + "\n".join(lines))
    (out / "report.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")
    return out / "report.md"


# -------------------------------------------------------------------- leave one team out

def load_rated_teams(folder) -> list:
    """
    [(name, graph, ratings)] from <folder>/<team>/graph.npz + peer.json ({member_id: rating > 0}).
    Ratings are returned in the graph's member order and scaled to add up to 1.
    """
    from fairshare_ml.graph.graph_builder import RepoGraph
    teams = []
    for path in sorted(Path(folder).glob("*/peer.json")):
        graph = RepoGraph.load_npz(path.parent / "graph.npz")
        ratings = json.loads(path.read_text(encoding="utf-8"))
        members = graph.node_ids["developer"]
        if set(ratings) != set(members):
            raise ValueError(f"{path}: peer.json must rate exactly the members {members}")
        values = np.array([ratings[m] for m in members], dtype=float)
        if (values < 0).any() or values.sum() <= 0:
            raise ValueError(f"{path}: ratings must be positive")
        teams.append((path.parent.name, graph, values / values.sum()))
    return teams


def fine_tune(model, teams: list, epochs: int = 20, lr: float = 1e-4, seed: int = 0):
    """A copy of the model fine-tuned with the peer loss on these teams (the original is unchanged)."""
    import torch

    from fairshare_ml.scoring.losses import peer_loss
    torch.manual_seed(seed)
    tuned = copy.deepcopy(model).train()
    optimiser = torch.optim.AdamW(tuned.parameters(), lr=lr)
    data = [(graph.to_heterodata(), torch.tensor(peer, dtype=torch.float32)) for _, graph, peer in teams]
    for epoch in range(epochs):
        random.Random(seed + epoch).shuffle(data)
        for graph, peer in data:
            optimiser.zero_grad()
            peer_loss(tuned(graph)["share"], peer).backward()
            optimiser.step()
    return tuned.eval()


def leave_one_team_out(model, teams: list, epochs: int = 20, lr: float = 1e-4, seed: int = 0, log=print) -> pd.DataFrame:
    """
    For every team: fine-tune on all the OTHER teams, then compare the held-out team's shares with its
    peer ratings. error = mean |share - rating|; also for the model before tuning and for equal shares.
    """
    from fairshare_ml.scoring.net import score_graph
    if len(teams) < 3:
        raise ValueError(f"leave-one-team-out needs at least 3 rated teams, found {len(teams)}")
    records = []
    for index, (name, graph, peer) in enumerate(teams):
        tuned = fine_tune(model, teams[:index] + teams[index + 1:], epochs, lr, seed)
        records.append({
            "team": name, "members": len(peer),
            "error_tuned": float(np.abs(np.array(score_graph(tuned, graph)["share"]) - peer).mean()),
            "error_untuned": float(np.abs(np.array(score_graph(model, graph)["share"]) - peer).mean()),
            "error_equal": float(np.abs(1 / len(peer) - peer).mean()),
        })
        log(f"[{index + 1}/{len(teams)}] {name}")
    return pd.DataFrame(records)


def loto_summary(table: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    records = []
    for column in ("error_tuned", "error_untuned", "error_equal"):
        mean, low, high = bootstrap_ci(table[column], n_boot)
        records.append({"scorer": column.removeprefix("error_"), "error": mean, "low": low, "high": high})
    return pd.DataFrame(records)
