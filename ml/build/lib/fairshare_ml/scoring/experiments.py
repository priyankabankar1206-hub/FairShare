"""
Experiment log: one line per training run in a JSON-lines file, so every number in the paper can be
traced to the exact code, data, settings and seed that produced it.

    log_run("experiments/log.jsonl", "full", config_dict, metrics, "models/full/seed0", "data/corpus", seed=0)
    records = read_log("experiments/log.jsonl")
    summarise(records)          # mean and spread over seeds, one row per run name

train() calls log_run for you when given experiment_log=...
"""
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def git_info(path=None) -> dict:
    """{'commit', 'dirty'} of the git repository around `path` (default: this package), or Nones if there is none."""
    folder = str(Path(path) if path else Path(__file__).resolve().parent)
    try:
        commit = subprocess.run(["git", "-C", folder, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", folder, "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip())
        return {"commit": commit, "dirty": dirty}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": None, "dirty": None}


def library_versions() -> dict:
    """Versions of python and the main libraries (None if a library is not installed)."""
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("torch", "torch_geometric", "numpy", "pandas", "networkx", "sklearn"):
        try:
            out[name] = __import__(name).__version__
        except Exception:
            out[name] = None
    return out


def corpus_info(corpus_dir) -> dict:
    """Which examples a corpus holds: path, count and a digest of every file name, size and meta.json."""
    folder = Path(corpus_dir)
    digest, count = hashlib.sha256(), 0
    for meta in sorted(folder.glob("ex_*/meta.json")):
        count += 1
        for file in sorted(meta.parent.glob("*")):
            if file.is_file():
                digest.update(f"{file.relative_to(folder).as_posix()}:{file.stat().st_size}".encode())
        digest.update(meta.read_bytes())
    return {"path": str(corpus_dir), "n_examples": count, "digest": digest.hexdigest()[:16]}


def log_run(log_path, name: str, config: dict, metrics: dict, model_dir, corpus_dir, seed: int | None = None, notes: str = "") -> dict:
    """
    Append one run to the log and return the record.

    name    - short label of the experiment (for example 'full', 'no_survival', 'b9_truth_only')
    config  - every setting needed to repeat the run (plain data)
    metrics - the results (plain numbers)
    """
    record = {
        "id": hashlib.sha1(f"{name}{seed}{datetime.now(timezone.utc).isoformat()}{model_dir}".encode()).hexdigest()[:10],
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "name": name, "seed": seed, "notes": notes, "model_dir": str(model_dir),
        "git": git_info(), "versions": library_versions(), "corpus": corpus_info(corpus_dir),
        "config": config, "metrics": metrics,
    }
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    return record


def read_log(log_path) -> list[dict]:
    """All records of a log file, oldest first ([] if the file does not exist)."""
    path = Path(log_path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarise(records: list[dict]) -> pd.DataFrame:
    """
    One row per run name: number of runs and, for every metric, its mean and standard deviation
    over the runs (columns '<metric>_mean' and '<metric>_std'; std is 0.0 for a single run).
    """
    rows = []
    for name in dict.fromkeys(r["name"] for r in records):
        runs = [r["metrics"] for r in records if r["name"] == name]
        row = {"name": name, "runs": len(runs)}
        for key in sorted({k for run in runs for k, v in run.items() if isinstance(v, (int, float))}):
            values = pd.Series([run[key] for run in runs if key in run], dtype=float)
            row[f"{key}_mean"], row[f"{key}_std"] = values.mean(), values.std(ddof=0)
        rows.append(row)
    return pd.DataFrame(rows).set_index("name") if rows else pd.DataFrame()
