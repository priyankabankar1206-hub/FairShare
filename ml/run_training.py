"""
Train FairShare-Net (or a baseline / ablation) on a corpus, or run the whole ablation study.

  python run_training.py data/corpus models/net-0.1                       # the main model
  python run_training.py data/corpus models/b9 --variant b9_truth_only    # baseline B9
  python run_training.py data/corpus models/study --ablations --seeds 5   # every variant x 5 seeds -> models/study/ablations.csv

Variants: full, b9_truth_only, sage (baseline B8), no_invariance, no_sensitivity, no_week,
no_complexity, no_survival, no_reach, no_review_edges (see fairshare_ml/scoring/ablations.py).
Every run is appended to --log (default experiments/log.jsonl).
Build the corpus first:  from fairshare_ml.scoring.training_data import build_corpus; build_corpus("data/corpus", 300, workers=4)
"""
import argparse
from dataclasses import replace

from fairshare_ml.scoring.ablations import ABLATIONS, ablation_config, run_ablations
from fairshare_ml.scoring.net import NetConfig
from fairshare_ml.scoring.training import TrainConfig, train


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus")
    parser.add_argument("out")
    parser.add_argument("--variant", default="full", choices=sorted(ABLATIONS))
    parser.add_argument("--ablations", action="store_true", help="train every variant (or --names) with --seeds seeds")
    parser.add_argument("--names", help="comma-separated variants for --ablations")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--semantic-dim", type=int, default=0, help="768 when the corpus was built with an encoder")
    parser.add_argument("--log", default="experiments/log.jsonl")
    parser.add_argument("--mined", help="folder of examples from real repositories (build_mined.py), invariance only")
    args = parser.parse_args()

    base = TrainConfig(epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, seed=args.seed,
                       net=NetConfig(semantic_dim=args.semantic_dim))
    if args.ablations:
        names = args.names.split(",") if args.names else None
        table = run_ablations(args.corpus, args.out, names, tuple(range(args.seeds)), base, args.log, mined_dir=args.mined)
        print(table.round(4).to_string())
        return
    config = replace(ablation_config(args.variant, base), model_version=args.variant)
    result = train(args.corpus, args.out, config, experiment_log=args.log, run_name=args.variant, mined_dir=args.mined)
    last = result["history"][-1]
    print(f"\n{args.variant}: {result['n_train']} train / {result['n_val']} validation examples")
    print({k: round(v, 4) for k, v in last.items()})


if __name__ == "__main__":
    main()
