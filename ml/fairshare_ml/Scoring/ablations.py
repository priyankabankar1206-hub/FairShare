"""
Baselines B8 and B9 and the ablations of section 5.8, as named variants of the training run.

    python -c "from fairshare_ml.scoring.ablations import *; print(run_ablations('data/corpus', 'models/ablations'))"

Every variant removes ONE thing from the full model; train it on the same corpus with five seeds:

  full             nothing removed (invariance + sensitivity + removal losses, HGT, all features)
  b9_truth_only    baseline B9: no invariance, no sensitivity, no removal; trained on RepoSim effort only
  sage             baseline B8 / 'HGT replaced by GraphSAGE': node types ignored
  no_invariance    the invariance loss removed
  no_sensitivity   the sensitivity and removal losses removed
  no_week          the week embedding removed
  no_complexity    the complexity-change feature zeroed
  no_survival      the survival features zeroed
  no_reach         the reach features zeroed and the depends_on edges removed
  no_review_edges  the reviewed edges removed (and the review-count feature zeroed)
"""
import copy
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import pandas as pd

from fairshare_ml.scoring.experiments import summarise
from fairshare_ml.scoring.training import TrainConfig, train


@dataclass(frozen=True)
class Ablation:
    """What a variant changes: loss weights, model settings, model kind and an input mask (see apply_mask)."""

    description: str
    weights: dict = field(default_factory=dict)
    net: dict = field(default_factory=dict)
    model: str = "hgt"
    mask: dict | None = None


ABLATIONS = {
    "full": Ablation("nothing removed"),
    "b9_truth_only": Ablation("baseline B9: only the RepoSim effort loss", weights={"invariance": 0.0, "sensitivity": 0.0, "removal": 0.0, "truth": 1.0}),
    "sage": Ablation("baseline B8: GraphSAGE, node types ignored", model="sage"),
    "no_invariance": Ablation("without the invariance loss", weights={"invariance": 0.0}),
    "no_sensitivity": Ablation("without the sensitivity and removal losses", weights={"sensitivity": 0.0, "removal": 0.0}),
    "no_week": Ablation("without the week embedding", net={"use_week": False}),
    "no_complexity": Ablation("complexity-change feature zeroed", mask={"zero": {"commit": ["complexity_delta"]}}),
    "no_survival": Ablation("survival features zeroed", mask={"zero": {"commit": ["surviving_code", "surviving_test", "surviving_doc", "survival"]}}),
    "no_reach": Ablation("reach features zeroed, depends_on edges removed", mask={
        "zero": {"commit": ["reach"], "code_unit": ["log_dependants", "log_dependencies"]},
        "drop_edges": [["code_unit", "depends_on", "code_unit"]]}),
    "no_review_edges": Ablation("reviewed edges removed", mask={
        "zero": {"pull_request": ["n_reviews"]}, "drop_edges": [["developer", "reviewed", "pull_request"]]}),
}


def ablation_config(name: str, base: TrainConfig | None = None) -> TrainConfig:
    """The TrainConfig of variant `name`, built from `base` (default TrainConfig()). KeyError for an unknown name."""
    if name not in ABLATIONS:
        raise KeyError(f"unknown variant {name!r}; choose from {sorted(ABLATIONS)}")
    ablation, base = ABLATIONS[name], copy.deepcopy(base or TrainConfig())
    return replace(base, weights=replace(base.weights, **ablation.weights), net=replace(base.net, **ablation.net),
                   model=ablation.model, mask=copy.deepcopy(ablation.mask))


def apply_mask(data, mask: dict | None):
    """
    A copy of a HeteroData with the mask applied (the original is not changed).

    mask['zero']       {node type: [feature names]}  those feature columns are set to 0
    mask['drop_edges'] [[source, name, target], ...]  those edge types lose every edge
    """
    if not mask:
        return data
    out = copy.deepcopy(data)
    for node_type, names in mask.get("zero", {}).items():
        columns = [out[node_type].x_names.index(n) for n in names]
        out[node_type].x[:, columns] = 0
    for edge_type in mask.get("drop_edges", []):
        store = out[tuple(edge_type)]
        store.edge_index = store.edge_index[:, :0]
        store.edge_time = store.edge_time[:0]
        if "edge_attr" in store:
            store.edge_attr = store.edge_attr[:0]
    return out


METRICS = ["val_gsi", "val_gws", "val_gws_removal", "truth", "val_gsi_mined"]


def run_ablations(corpus_dir, out_root, names=None, seeds=(0, 1, 2, 3, 4), base: TrainConfig | None = None,
                  experiment_log=None, log=print, mined_dir=None) -> pd.DataFrame:
    """
    Train every named variant (default: all) with every seed on one corpus and return the summary
    table (one row per variant: mean and std over seeds of the validation metrics; see METRICS).

    Models go to <out_root>/<variant>/seed<k>/ and the table to <out_root>/ablations.csv. A run
    whose folder already holds a model is not trained again (its history is read), so an
    interrupted run can be restarted. gsi: lower is better; gws and gws_removal: higher is better.
    """
    names = list(names or ABLATIONS)
    out_root = Path(out_root)
    records = []
    for name in names:
        for seed in seeds:
            folder = out_root / name / f"seed{seed}"
            config = replace(ablation_config(name, base), seed=seed, model_version=f"{name}-seed{seed}")
            if (folder / "model.pt").exists():
                history = [json.loads(l) for l in (folder / "history.jsonl").read_text().splitlines()]
            else:
                log(f"training {name} seed {seed}")
                history = train(corpus_dir, folder, config, log=lambda s: None, experiment_log=experiment_log, run_name=name,
                                mined_dir=mined_dir)["history"]
            metrics = {k: history[-1][k] for k in METRICS if k in history[-1]}
            records.append({"name": name, "seed": seed, "metrics": metrics})
    table = summarise(records)
    out_root.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_root / "ablations.csv")
    return table
