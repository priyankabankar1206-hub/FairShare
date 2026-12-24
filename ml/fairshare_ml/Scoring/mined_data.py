"""
Training examples from mined open-source repositories (real histories with gamed copies).

One example is a folder <out>/ex_00000 with
  base.npz     graph of the repository's main line, rewritten by the same code as the gamed copies
  <T1..T8>.npz graph after one gaming transform (transforms that cannot be applied are left out)
  meta.json    "kind": "mined", repository, licence, commit, transforms {name: developer index}

Nobody knows who really did how much in a real repository, so these examples have no truth, plus
or minus graph: they train the invariance rule only. Train them together with simulated examples
(train(..., mined_dir=...)); on their own, a model that gives everybody the same share would be perfect.

    python build_mined.py data/corpus_repos data/mined data/corpus_mined --n 60

Only mostly linear histories are used, because the transforms follow the main line of history.
Developers are stored as m_0, m_1, ...: no names or e-mails are written to the examples.
"""
import json
import random
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from fairshare_ml.benchmark.gaming import (TRANSFORMS, TransformNotApplicable, apply_transform, load_history,
                                           write_history)
from fairshare_ml.corpus.members import members_from_history
from fairshare_ml.corpus.miner import read_corpus
from fairshare_ml.encoder.embeddings import make_encoder
from fairshare_ml.fsutil import remove_tree
from fairshare_ml.scoring.training_data import _graph

MIN_MEMBERS = 2  # with one person every share is 1 and there is nothing to learn


def select_repositories(rows: list[dict], max_merge_fraction: float = 0.05, max_commits: int = 800) -> list[dict]:
    """The rows of corpus_repos.csv that are linear enough and small enough, in their original order."""
    chosen = []
    for row in rows:
        if row["merge_commits"] in (None, ""):  # not measured (see miner.refresh_metrics)
            continue
        commits, merges = int(row["commit_count"]), int(row["merge_commits"])
        if 0 < commits <= max_commits and merges / commits <= max_merge_fraction:
            chosen.append(row)
    return chosen


def build_mined_example(repo_path: str, out_dir, seed: int = 0, transforms=tuple(TRANSFORMS),
                        encoder: str | None = None, info: dict | None = None) -> dict:
    """
    Write one example for the repository at repo_path (checked out at the wanted commit) to out_dir
    (must not exist) and return its meta dict. info is copied into meta (name, licence, commit).
    ValueError if the repository has fewer than 2 members or no transform can be applied.
    """
    out = Path(out_dir)
    out.mkdir(parents=True)
    rng = random.Random(f"mined:{seed}")
    model = make_encoder(encoder) if encoder else None
    cache = out / "embeddings"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        records = load_history(str(repo_path))
        base = str(write_history(records, tmp / "base"))
        found = members_from_history(base)
        if len(found) < MIN_MEMBERS:
            raise ValueError("fewer than 2 members on the main line")
        members = [{"member_id": f"m_{i}", "emails": m["emails"]} for i, m in enumerate(found)]

        def graph(repo: str, tag: str):
            return _graph({"team_id": tag, "repo_path": repo, "members": members}, model, cache)

        graph(base, f"base_{seed}").save(out / "base.npz")
        # the e-mail exactly as each member wrote it in the history
        written = {r.author_email.strip().lower(): r.author_email for r in load_history(base)}
        players = [(i, written[e]) for i, m in enumerate(members) for e in m["emails"][:1] if e in written]
        meta = {"kind": "mined", **(info or {}), "seed": seed, "members": len(members), "encoder": encoder,
                "transforms": {}, "skipped": {}}
        for name in transforms:
            person, email = rng.choice(players)
            try:
                gamed = apply_transform(base, tmp / name, name, email, seed=seed)
                graph(str(gamed), f"{name}_{seed}").save(out / f"{name}.npz")
            except (TransformNotApplicable, ImportError) as error:
                meta["skipped"][name] = str(error)
                continue
            meta["transforms"][name] = person
        if not meta["transforms"]:
            raise ValueError("no gaming transform could be applied")
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def _build_task(args):
    """(folder, error text or None). One broken repository must not stop the whole run."""
    repo, folder, seed, transforms, encoder, info = args
    try:
        build_mined_example(repo, folder, seed, transforms, encoder, info)
    except Exception as error:
        if Path(folder).exists():
            remove_tree(folder)
        return folder, f"{info['full_name']}: {type(error).__name__}: {error}"
    return folder, None


def build_mined_corpus(corpus_repos_dir, clones_dir, out_dir, n: int | None = None, seed: int = 0,
                       transforms=tuple(TRANSFORMS), max_merge_fraction: float = 0.05, max_commits: int = 800,
                       workers: int = 1, encoder: str | None = None, log=print) -> list[Path]:
    """
    Build an example for each selected repository that has a clone in clones_dir (see
    miner.clone_accepted), at most n of them. Finished examples are kept, so an interrupted run can
    be started again. Repositories that fail are written to <out_dir>/failures.txt and skipped.
    Returns the finished example folders. ex_<i> is the repository with id i in corpus_repos.csv.
    """
    clones_dir, out_dir = Path(clones_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    finished, tasks = [], []
    for row in select_repositories(read_corpus(corpus_repos_dir), max_merge_fraction, max_commits):
        if n is not None and len(finished) + len(tasks) >= n:
            break
        repo = clones_dir / row["full_name"].replace("/", "__")
        if not (repo / ".git").exists():
            continue
        folder = out_dir / f"ex_{int(row['id']):05d}"
        if (folder / "meta.json").exists():
            finished.append(folder)
            continue
        if folder.exists():
            remove_tree(folder)
        info = {key: row[key] for key in ("full_name", "licence", "head_sha")}
        tasks.append((str(repo), str(folder), seed + int(row["id"]), transforms, encoder, info))

    failures = []

    def collect(results):
        for done, (folder, error) in enumerate(results, 1):
            if error:
                failures.append(error)
                log(f"[{done}/{len(tasks)}] skipped {error}")
            else:
                finished.append(Path(folder))
                log(f"[{done}/{len(tasks)}] built {Path(folder).name}")

    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(workers) as pool:
            collect(pool.map(_build_task, tasks))
    else:
        collect(map(_build_task, tasks))
    (out_dir / "failures.txt").write_text("".join(f"{line}\n" for line in failures), encoding="utf-8")
    return sorted(finished)
