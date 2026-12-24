"""
The paper's tables, built from trained models and a test corpus. Used by run_benchmark.py.

A model is only scored on teams it did not train on. Seeds of one variant are averaged per team, and
every table compares all methods on the same teams. Intervals are 95% bootstrap over teams.
"""
import json
from pathlib import Path

import pandas as pd

from fairshare_ml.scoring import evaluation as ev
from fairshare_ml.scoring.training import corpus_folders

NAMES = {
    "b1": "B1", "b2": "B2", "b3": "B3", "b4": "B4", "b5": "B5", "b6": "B6",
    "b6_betweenness": "B6 (betweenness)", "b7": "B7 FairShare-Lite",
    "sage": "B8 GraphSAGE", "b9_truth_only": "B9 effort loss only", "full": "FairShare-Net",
}
MAIN = list(NAMES)
ABLATION = ["full", "no_invariance", "no_sensitivity", "no_week", "no_complexity", "no_survival",
            "no_reach", "no_review_edges"]
KINDS = {"gaming": "Gaming movement", "plus": "Added work", "minus": "Removed work"}


def study_models(study_dir) -> dict:
    """{variant: [model folders]} from <study>/<variant>/seed<k>/model.pt."""
    models: dict = {}
    for file in sorted(Path(study_dir).glob("*/seed*/model.pt")):
        models.setdefault(file.parent.parent.name, []).append(file.parent)
    return models


def unseen_folders(folders: list, corpus_dir, model_dir) -> set:
    """Test folders this model did not train on: not in its training split, by path or by simulator seed."""
    keep = ev.held_out(folders, corpus_dir, [model_dir])
    config = json.loads((Path(model_dir) / "config.json").read_text())
    trained_on = config.get("corpus")
    if trained_on and Path(trained_on).resolve() != Path(corpus_dir).resolve():
        val = set(config.get("val_examples") or [])
        seeds = {json.loads((f / "meta.json").read_text()).get("seed")
                 for f in corpus_folders(trained_on) if f.name not in val} - {None}
        keep = [f for f in keep if json.loads((f / "meta.json").read_text()).get("seed") not in seeds]
    return set(keep)


def collect(corpus_dir, models: dict, baselines: bool, log=print) -> pd.DataFrame:
    """rows.csv format (evaluation.COLUMNS): one row per team, method and test."""
    from fairshare_ml.scoring.net import load_model
    folders = corpus_folders(corpus_dir)
    loaded = {label: [(load_model(d), unseen_folders(folders, corpus_dir, d)) for d in dirs]
              for label, dirs in models.items()}
    usable = [f for f in folders if all(any(f in unseen for _, unseen in runs) for runs in loaded.values())]
    if not usable:
        raise ValueError(f"no team in {corpus_dir} is unseen by every method; build a test corpus with another seed")
    rows = []
    for index, folder in enumerate(usable, 1):
        example = ev.load_example(folder)
        meta = example["meta"]
        for label, runs in loaded.items():
            for model, unseen in runs:
                if folder in unseen:
                    rows += ev.measure(folder.name, label, ev.model_shares(model, example), meta)
        if baselines and meta.get("kind") != "mined":
            cache = folder / "baselines.json"
            if cache.exists():
                computed = json.loads(cache.read_text())
            else:
                computed = ev.baseline_shares(example)
                cache.write_text(json.dumps(computed))
            for label, shares in computed.items():
                rows += ev.measure(folder.name, label, shares, meta)
        log(f"[{index}/{len(usable)}] {folder.name}")
    frame = pd.DataFrame(rows, columns=ev.COLUMNS)
    return frame.groupby(["team", "scorer", "test"], as_index=False, sort=False)[
        ["movement", "person_change", "met"]].mean()


# ------------------------------------------------------------------------------- tables

def _cell(row, column: str) -> str:
    value, low, high = row[column], row[f"{column}_low"], row[f"{column}_high"]
    if pd.isna(value):
        return "-"
    return f"{value:.3f}" if pd.isna(low) else f"{value:.3f} [{low:.3f}, {high:.3f}]"


def _order(rows: pd.DataFrame, wanted: list) -> list:
    present = set(rows["scorer"])
    extra = sorted(present - set(MAIN) - set(ABLATION))  # --model labels of the user's own
    return [s for s in wanted if s in present] + (extra if wanted == MAIN else [])


def gaming_wide(rows: pd.DataFrame, methods: list, n_boot: int) -> pd.DataFrame:
    """Mean share movement per method and transform; lower is better."""
    table = ev.gaming_table(rows, n_boot).set_index(["scorer", "test"])
    tests = sorted({t for _, t in table.index if t != "all"}, key=lambda t: int(t[1:]))
    records = []
    for method in methods:
        record = {"method": NAMES.get(method, method)}
        for test in tests:
            key = (method, test)
            record[test] = f"{table.loc[key, 'movement']:.3f}" if key in table.index else "-"
        record["All"] = _cell(table.loc[(method, "all")], "movement") if (method, "all") in table.index else "-"
        records.append(record)
    return pd.DataFrame(records)


def genuine_wide(rows: pd.DataFrame, methods: list, n_boot: int) -> pd.DataFrame:
    """Change of the person's share when real work is added or removed, and how often the margin is reached."""
    table = ev.genuine_table(rows, n_boot)
    table = table.set_index(["scorer", "test"]) if len(table) else table
    records = []
    for method in methods:
        record = {"method": NAMES.get(method, method)}
        for test, label in (("plus", "Added"), ("minus", "Removed")):
            found = len(table) > 0 and (method, test) in table.index
            row = table.loc[(method, test)] if found else None
            record[f"{label}: share change"] = _cell(row, "person_change") if found else "-"
            record[f"{label}: margin met"] = f"{row['met']:.0%}" if found else "-"
        records.append(record)
    return pd.DataFrame(records)


def versus(rows: pd.DataFrame, methods: list, reference: str, n_boot: int) -> pd.DataFrame:
    """Each method minus the reference on the same teams; * = the interval excludes 0."""
    table = ev.paired_differences(rows[rows["scorer"].isin(methods)], reference, n_boot)
    records = []
    for method in methods:
        if method == reference:
            continue
        record = {"method": NAMES.get(method, method)}
        for kind, label in KINDS.items():
            match = table[(table["scorer"] == method) & (table["test"] == kind)] if len(table) else table
            if not len(match) or pd.isna(match.iloc[0]["difference"]):
                record[label] = "-"
                continue
            row = match.iloc[0]
            real = row["low"] > 0 or row["high"] < 0  # False when the interval is NaN
            record[label] = _cell(row.rename({"low": "difference_low", "high": "difference_high"}),
                                  "difference") + (" *" if real else "")
        records.append(record)
    return pd.DataFrame(records)


def build_tables(rows: pd.DataFrame, n_boot: int = 2000) -> dict:
    """{file name: (title, table)} for the simulated test teams."""
    tables: dict = {}
    main = _order(rows, MAIN)
    main_rows = rows[rows["scorer"].isin(main)]
    if main:
        tables["gaming"] = ("Gaming: mean share movement (lower is better)", gaming_wide(main_rows, main, n_boot))
        tables["genuine"] = ("Genuine work: added should be positive, removed negative",
                             genuine_wide(main_rows, main, n_boot))
        reference = "full" if "full" in main else "b7" if "b7" in main else None
        if reference and len(main) > 1:
            tables["differences"] = (f"Difference from {NAMES[reference]} (method minus reference)",
                                     versus(rows, main, reference, n_boot))
    ablation = _order(rows, ABLATION)
    if "full" in ablation and len(ablation) > 1:
        part = rows[rows["scorer"].isin(ablation)]
        both = gaming_wide(part, ablation, n_boot)[["method", "All"]].rename(columns={"All": "Gaming movement"})
        tables["ablations"] = ("Ablations", both.merge(genuine_wide(part, ablation, n_boot), on="method"))
        tables["ablation_differences"] = ("Ablations: variant minus FairShare-Net",
                                          versus(rows, ablation, "full", n_boot))
    return tables


def to_markdown(title: str, table: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in table.values]
    return f"## {title}\n\n" + "\n".join(lines)
