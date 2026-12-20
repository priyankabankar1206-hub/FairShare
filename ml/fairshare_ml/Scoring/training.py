"""
Training and checking FairShare-Net (offline; not part of the running product).

    from fairshare_ml.scoring.training_data import build_corpus
    from fairshare_ml.scoring.training import TrainConfig, train
    build_corpus("data/corpus", n=300, workers=4)               # once; slow, resumable
    train("data/corpus", "models/net-0.1", TrainConfig(seed=0))

Each step reads one example (base graph G, gamed copies t(G), injected graph G+), runs the model on
all of them and applies the losses in losses.py. Training uses the rules only (no peer ratings).
Hundreds of nodes per graph is small: a laptop CPU is enough.

Variants for the paper (same corpus):
  main model      TrainConfig()                                   invariance + sensitivity (+ removal)
  ablation        TrainConfig(weights=LossWeights(invariance=0))  without the invariance loss
  ablation        TrainConfig(weights=LossWeights(sensitivity=0, removal=0))   without the sensitivity loss
  baseline B9     TrainConfig(weights=LossWeights(0, 0, 0, 1, 0)) neither loss: RepoSim truth only
"""
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from fairshare_ml.scoring.losses import LossWeights, total_loss
from fairshare_ml.scoring.net import FairShareNet, GraphSAGEBaseline, NetConfig, save_model
from fairshare_ml.scoring.training_data import load_example


@dataclass
class TrainConfig:
    """Settings from the plan: hidden 64, AdamW, lr 0.001, weight decay 0.0001, margin 0.05."""

    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    margin: float = 0.05
    batch_size: int = 4
    val_fraction: float = 0.2
    seed: int = 0
    model_version: str = "net-0.1"
    net: NetConfig = field(default_factory=NetConfig)
    weights: LossWeights = field(default_factory=LossWeights)
    model: str = "hgt"            # "hgt" = FairShare-Net, "sage" = baseline B8 (GraphSAGE, node types ignored)
    mask: dict | None = None      # input ablation, see ablations.apply_mask


def corpus_folders(corpus_dir) -> list[Path]:
    """The finished examples (folders with meta.json) in a corpus, sorted by name."""
    return sorted(p.parent for p in Path(corpus_dir).glob("ex_*/meta.json"))


class Example:
    """One corpus example turned into HeteroData and tensors (loaded once, reused every epoch)."""

    def __init__(self, folder, mask: dict | None = None):
        from fairshare_ml.scoring.ablations import apply_mask
        raw = load_example(folder)
        self.folder = Path(folder)
        self.base = apply_mask(raw["base"].to_heterodata(), mask)
        self.gamed = {name: (apply_mask(graph.to_heterodata(), mask), person) for name, (graph, person) in raw["gamed"].items()}
        self.plus = apply_mask(raw["plus"].to_heterodata(), mask)
        self.person_plus = raw["meta"]["person_plus"]
        self.minus = apply_mask(raw["minus"].to_heterodata(), mask) if raw["minus"] is not None else None
        self.person_minus = raw["meta"].get("person_minus")
        self.truth_base = torch.tensor(raw["meta"]["truth_base"], dtype=torch.float32)


def evaluate(model: FairShareNet, examples: list) -> dict:
    """
    The two robustness numbers of the plan on these examples (model in evaluation mode).

    gsi  Gaming Sensitivity Index: mean absolute change of a share under a gaming transform (lower is better)
    gws  Genuine-Work Sensitivity: mean rise of the share of the person who got injected work (higher is better)
    gws_removal  the mirror: mean fall of the share of the person whose work was removed (higher is better)
    Also gsi_by_transform. Values are 0.0 when there is nothing to average.
    """
    model.eval()
    per_transform: dict = {}
    gains, drops = [], []
    with torch.no_grad():
        for example in examples:
            base = model(example.base)["share"]
            for name, (graph, _) in example.gamed.items():
                per_transform.setdefault(name, []).append(float((model(graph)["share"] - base).abs().mean()))
            gains.append(float(model(example.plus)["share"][example.person_plus] - base[example.person_plus]))
            if example.minus is not None:
                drops.append(float(base[example.person_minus] - model(example.minus)["share"][example.person_minus]))
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0
    return {
        "gsi": mean([v for values in per_transform.values() for v in values]),
        "gsi_by_transform": {name: mean(values) for name, values in sorted(per_transform.items())},
        "gws": mean(gains),
        "gws_removal": mean(drops),
    }


def _loss_for(model, example: Example, config: TrainConfig):
    base = model(example.base)["share"]
    gamed = [model(graph)["share"] for graph, _ in example.gamed.values()]
    plus = model(example.plus)["share"]
    minus = model(example.minus)["share"] if example.minus is not None else None
    return total_loss(base, gamed, plus, example.person_plus, config.weights, config.margin, truth=example.truth_base,
                      minus=minus, person_minus=example.person_minus)


def build_model(config: TrainConfig):
    """FairShareNet, or the GraphSAGE baseline when config.model == 'sage'."""
    if config.model == "sage":
        return GraphSAGEBaseline(config.net)
    if config.model == "hgt":
        return FairShareNet(config.net)
    raise ValueError(f"unknown model {config.model!r}; use 'hgt' or 'sage'")


def train(corpus_dir, out_dir, config: TrainConfig | None = None, log=print, experiment_log=None, run_name: str | None = None) -> dict:
    """
    Train on the corpus and save the model to out_dir (see net.save_model: never overwrites).

    The examples are split into training and validation by `val_fraction` (whole examples, chosen
    with `seed`). Writes model.pt, config.json and history.jsonl (one line per epoch with the mean
    loss parts and the validation gsi / gws). Returns {"history": [...], "n_train", "n_val"}.
    experiment_log: path of a JSON-lines file; the run is appended to it (see experiments.log_run)
    under run_name (default: the model_version).
    """
    config = config or TrainConfig()
    folders = corpus_folders(corpus_dir)
    if len(folders) < 2:
        raise ValueError(f"need at least 2 finished examples in {corpus_dir}, found {len(folders)}")
    out_dir = Path(out_dir)
    if (out_dir / "model.pt").exists():
        raise FileExistsError(f"{out_dir} already holds a model; use a new model_version folder")

    random.seed(config.seed)
    torch.manual_seed(config.seed)
    order = list(folders)
    random.Random(config.seed).shuffle(order)
    n_val = max(1, round(len(order) * config.val_fraction))
    val = [Example(f, config.mask) for f in order[:n_val]]
    train_set = [Example(f, config.mask) for f in order[n_val:]]

    model = build_model(config)
    optimiser = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    history = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        random.Random(config.seed + epoch).shuffle(train_set)
        sums: dict = {}
        for start in range(0, len(train_set), config.batch_size):
            batch = train_set[start:start + config.batch_size]
            optimiser.zero_grad()
            total = 0.0
            for example in batch:
                loss, parts = _loss_for(model, example, config)
                (loss / len(batch)).backward()
                total += float(loss.detach())
                for name, value in parts.items():
                    sums[name] = sums.get(name, 0.0) + value
            optimiser.step()
        record = {"epoch": epoch, **{k: v / len(train_set) for k, v in sums.items()}, **{
            f"val_{k}": v for k, v in evaluate(model, val).items() if k != "gsi_by_transform"}}
        history.append(record)
        log(json.dumps(record))

    extra = {"train": {k: v for k, v in asdict(config).items() if k != "net"}, "corpus": str(corpus_dir),
             "n_train": len(train_set), "n_val": len(val), "val_examples": [f.name for f in order[:n_val]]}
    extra["model_version"] = config.model_version
    save_model(model, out_dir, extra)
    (out_dir / "history.jsonl").write_text("\n".join(json.dumps(r) for r in history) + "\n")
    if experiment_log:
        from fairshare_ml.scoring.experiments import log_run
        final = {k: v for k, v in history[-1].items() if k != "epoch"}
        log_run(experiment_log, run_name or config.model_version, {**asdict(config), "epochs_run": len(history)}, final,
                out_dir, corpus_dir, seed=config.seed)
    return {"history": history, "n_train": len(train_set), "n_val": len(val)}
