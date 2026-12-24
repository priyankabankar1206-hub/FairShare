"""
Training examples for FairShare-Net (section 5.6): simulated teams, gamed copies, injected work.

One example is a folder with
  base.npz     graph of the simulated repository G
  <T1..T8>.npz graph of G after one gaming transform t(G) (a transform that cannot be applied, or
               needs a missing tool such as black, is left out and not listed in meta.json)
  plus.npz     graph of G+ : G after real work was injected for one person
  minus.npz    graph of G- : the team with one person's substantive commits removed (the mirror
               of G+; absent when nobody has enough work for the margin to be fair)
  meta.json    profiles, seed, who played each transform, who got the injected work, who lost work,
               and the RepoSim ground-truth shares of G, G+ and G-. G is simulated with
               independent=True so that G- is the same team with the same events

Building an example needs git and takes a minute or more, so build_corpus() writes them to disk once
(resumable) and training only reads them. No torch is needed here.
"""
import json
import random
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from fairshare_ml.benchmark.gaming import TRANSFORMS, TransformNotApplicable, apply_transform, load_history
from fairshare_ml.benchmark.injection import inject_real_work, remove_real_work
from fairshare_ml.benchmark.reposim import ground_truth, members_for, simulate, write_repo
from fairshare_ml.benchmark.reviews import pull_requests_for, reviews_for
from fairshare_ml.benchmark.sim_config import PROFILES
from fairshare_ml.encoder.embeddings import embed_repository, make_encoder
from fairshare_ml.fsutil import remove_tree
from fairshare_ml.graph.graph_builder import RepoGraph, build_graph

COMMON = ["steady", "steady", "heavy_lifter", "reviewer", "tester", "late_starter"]
RISKY = ["free_rider", "gamer"]
INJECTION_COMPLEXITIES = (6, 10, 16, 24, 36, 50)
MIN_COMMITS_AFTER_REMOVAL = 5  # a team left with (almost) no history teaches nothing


def random_profiles(rng: random.Random) -> list[str]:
    """3 to 6 profiles; each slot has a 30% chance of being a free-rider or gamer."""
    return [rng.choice(RISKY) if rng.random() < 0.3 else rng.choice(COMMON) for _ in range(rng.randint(3, 6))]


def truth_shares(sim) -> list[float]:
    """RepoSim's known share of the team's effort for every person."""
    return [row["total_share"] for row in ground_truth(sim)]


def injection_for_margin(sim, person: int, margin: float, seed: int):
    """
    sim with real work injected for `person`, using the smallest complexity from
    INJECTION_COMPLEXITIES whose effect on the known effort share is at least `margin`
    (the largest complexity if none reaches it), so the margin asked of the model is fair.
    """
    before = truth_shares(sim)[person]
    for complexity in INJECTION_COMPLEXITIES:
        plus = inject_real_work(sim, person, seed=seed, complexity=complexity)
        if truth_shares(plus)[person] - before >= margin:
            break
    return plus


def _graph(request: dict, encoder, cache_dir) -> RepoGraph:
    """Graph of a repository, with code-change vectors when an encoder is given."""
    vectors = embed_repository(request["repo_path"], encoder, cache_dir) if encoder is not None else None
    return build_graph(request, embeddings=vectors)


def _request(sim, repo: str, tag: str, index_map=None) -> dict:
    return {"team_id": tag, "repo_path": repo, "members": members_for(sim), "reviews": reviews_for(sim),
            "pull_requests": pull_requests_for(sim, repo, index_map)}


def _t1_index_map(original: list, rewritten: list):
    """Original commit index -> index after T1 split one commit into several pieces."""
    first = next((i for i, (a, b) in enumerate(zip(original, rewritten)) if a != b), len(original))
    extra = len(rewritten) - len(original)
    return lambda i: i if i < first else (first + extra if i == first else i + extra)


def build_example(out_dir, profiles: list[str], seed: int, transforms=tuple(TRANSFORMS), margin: float = 0.05,
                  weeks: int = 12, encoder: str | None = None) -> dict:
    """
    Write one example to out_dir (must not exist) and return its meta dict.

    transforms - which of T1..T8 to include; each is played by a random person of the team
    margin     - see injection_for_margin
    encoder    - None, or an encoder spec ('hashing', 'hf:<model>') for make_encoder: every graph then
                 carries code-change vectors (cached in <out_dir>/embeddings, shared by all its graphs)
    """
    out = Path(out_dir)
    out.mkdir(parents=True)
    rng = random.Random(f"example:{seed}")
    sim = simulate(profiles, seed, weeks=weeks, independent=True)
    meta = {"profiles": profiles, "seed": seed, "weeks": weeks, "margin": margin, "transforms": {},
            "skipped": {}, "truth_base": truth_shares(sim), "encoder": encoder}
    model = make_encoder(encoder) if encoder else None
    cache = out / "embeddings"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        repo = str(write_repo(sim, tmp / "base"))
        _graph(_request(sim, repo, f"base_{seed}"), model, cache).save(out / "base.npz")
        original = load_history(repo)
        authors = {r.author_email for r in original}
        committers = [p.index for p in sim.people if p.email in authors]  # a transform needs a commit to work on

        for name in transforms:
            person = rng.choice(committers)
            try:
                gamed = apply_transform(repo, tmp / name, name, sim.people[person].email, seed=seed)
            except (TransformNotApplicable, ImportError) as error:
                meta["skipped"][name] = str(error)
                continue
            index_map = _t1_index_map(original, load_history(str(gamed))) if name == "T1" else None
            _graph(_request(sim, str(gamed), f"{name}_{seed}", index_map), model, cache).save(out / f"{name}.npz")
            meta["transforms"][name] = person

        person = rng.randrange(len(sim.people))
        plus = injection_for_margin(sim, person, margin, seed)
        plus_repo = str(write_repo(plus, tmp / "plus"))
        _graph(_request(plus, plus_repo, f"plus_{seed}"), model, cache).save(out / "plus.npz")
        meta["person_plus"], meta["truth_plus"] = person, truth_shares(plus)

        meta["person_minus"], meta["truth_minus"] = None, None
        base_truth = meta["truth_base"]
        candidates = [i for i, share in enumerate(base_truth) if share >= 1.5 * margin]
        if candidates:
            lost = rng.choice(candidates)
            minus = remove_real_work(profiles, seed, lost, weeks=weeks, fraction=1.0)
            minus_truth = truth_shares(minus)
            if base_truth[lost] - minus_truth[lost] >= margin and len(minus.commits) >= MIN_COMMITS_AFTER_REMOVAL:
                minus_repo = str(write_repo(minus, tmp / "minus"))
                _graph(_request(minus, minus_repo, f"minus_{seed}"), model, cache).save(out / "minus.npz")
                meta["person_minus"], meta["truth_minus"] = lost, minus_truth
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def load_example(path) -> dict:
    """{'base', 'gamed': {name: (RepoGraph, person)}, 'plus', 'minus' (RepoGraph or None), 'meta'}"""
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text())
    return {
        "base": RepoGraph.load_npz(path / "base.npz"),
        "gamed": {n: (RepoGraph.load_npz(path / f"{n}.npz"), p) for n, p in meta["transforms"].items()},
        "plus": RepoGraph.load_npz(path / "plus.npz") if (path / "plus.npz").exists() else None,
        "minus": RepoGraph.load_npz(path / "minus.npz") if (path / "minus.npz").exists() else None,
        "meta": meta,
    }


def _build_task(args):
    out_dir, profiles, seed, transforms, margin, weeks, encoder = args
    build_example(out_dir, profiles, seed, transforms, margin, weeks, encoder)
    return seed


def build_corpus(out_dir, n: int, seed: int = 0, transforms=tuple(TRANSFORMS), margin: float = 0.05,
                 weeks: int = 12, workers: int = 1, encoder: str | None = None) -> list[Path]:
    """
    Build examples ex_00000 ... ex_{n-1} in out_dir. Examples that already exist and are complete
    (have meta.json) are kept, so an interrupted run can simply be started again.
    Returns the folders of all n examples. Use workers > 1 to build several at once.
    encoder: see build_example (a spec text, so it can be sent to the worker processes).
    """
    assert all(p in PROFILES for p in COMMON + RISKY)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(f"corpus:{seed}")
    tasks, folders = [], []
    for i in range(n):
        profiles, example_seed = random_profiles(rng), rng.randrange(10**6)
        folder = out_dir / f"ex_{i:05d}"
        folders.append(folder)
        if (folder / "meta.json").exists():
            continue
        if folder.exists():  # an interrupted example: start it again
            remove_tree(folder)
        tasks.append((str(folder), profiles, example_seed, transforms, margin, weeks, encoder))
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(_build_task, tasks))
    else:
        for task in tasks:
            _build_task(task)
    return folders
