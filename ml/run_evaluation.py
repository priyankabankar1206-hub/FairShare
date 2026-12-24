"""
Evaluation tables.

  python run_evaluation.py data/corpus_test results/eval --baselines
  python run_evaluation.py data/corpus_test results/eval --model net=models/net-0.1 --baselines --reference b7
  python run_evaluation.py data/real_teams results/loto --model net=models/net-0.1 --leave-one-team-out
"""
import argparse
from pathlib import Path

from fairshare_ml.scoring import evaluation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus")
    parser.add_argument("out")
    parser.add_argument("--model", action="append", default=[], help="label=folder of a trained model; repeatable")
    parser.add_argument("--baselines", action="store_true", help="also b1-b7 (simulated examples only; slow)")
    parser.add_argument("--reference", help="scorer the others are compared with, for example b7")
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--leave-one-team-out", action="store_true", help="corpus holds rated teams (graph.npz, peer.json)")
    args = parser.parse_args()
    models = dict(item.split("=", 1) for item in args.model)

    if args.leave_one_team_out:
        if len(models) != 1:
            parser.error("--leave-one-team-out needs exactly one --model")
        from fairshare_ml.scoring.net import load_model
        table = evaluation.leave_one_team_out(load_model(next(iter(models.values()))), evaluation.load_rated_teams(args.corpus))
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        table.to_csv(out / "loto_teams.csv", index=False)
        summary = evaluation.loto_summary(table, args.boot)
        summary.to_csv(out / "loto_summary.csv", index=False)
        print(summary.round(4).to_string(index=False))
        return

    if not models and not args.baselines:
        parser.error("give --model and/or --baselines")
    rows = evaluation.evaluate_corpus(args.corpus, models, args.baselines)
    print(f"report: {evaluation.write_report(rows, args.out, args.reference, args.boot)}")


if __name__ == "__main__":
    main()
