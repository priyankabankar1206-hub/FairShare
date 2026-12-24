"""
Print the paper's tables with one command.

  python run_benchmark.py data/corpus_test results/paper --study models/study
  python run_benchmark.py data/corpus_test results/paper --model full=models/net-0.1
  optional: --mined data/corpus_mined_test  --real-teams data/real_teams

Writes tables.md, one CSV per table and rows.csv into the output folder.
Build the test corpus with a different seed from the training corpus:
  build_corpus("data/corpus_test", 100, seed=1000, workers=4)
"""
import argparse
from pathlib import Path

import pandas as pd

from fairshare_ml.scoring import evaluation, paper_tables


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Print the paper's tables.")
    parser.add_argument("corpus", help="simulated test corpus")
    parser.add_argument("out")
    parser.add_argument("--study", help="folder written by run_training.py --ablations")
    parser.add_argument("--model", action="append", default=[], help="label=folder; repeatable ('full' = FairShare-Net)")
    parser.add_argument("--mined", help="examples from real repositories (gaming table only)")
    parser.add_argument("--real-teams", help="rated teams for the leave-one-team-out peer agreement table")
    parser.add_argument("--no-baselines", action="store_true", help="skip B1-B7 (they are slow the first time)")
    parser.add_argument("--boot", type=int, default=2000)
    args = parser.parse_args(argv)

    models = paper_tables.study_models(args.study) if args.study else {}
    if args.study and not models:
        parser.error(f"no trained models in {args.study}")
    for item in args.model:
        label, _, folder = item.partition("=")
        if not (Path(folder) / "model.pt").exists():
            parser.error(f"--model {item}: expected label=folder with a model.pt")
        models[label] = [Path(folder)]
    if not models and args.no_baselines:
        parser.error("nothing to compare: give --study or --model, or drop --no-baselines")

    notes = [f"Seeds per model: " + ", ".join(f"{k} {len(v)}" for k, v in models.items())] if models else []
    rows = paper_tables.collect(args.corpus, models, not args.no_baselines)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out / "rows.csv", index=False)
    tables = paper_tables.build_tables(rows, args.boot)
    notes.insert(0, f"{rows['team'].nunique()} simulated test teams. 95% bootstrap intervals over teams.")
    notes.append("Low gaming movement only counts if added and removed work still move the share.")

    if args.mined:
        if models:
            real = paper_tables.collect(args.mined, models, False)
            methods = [m for m in models if m in set(real["scorer"])]
            tables["mined"] = (f"Gaming on real repositories ({real['team'].nunique()} repositories)",
                               paper_tables.gaming_wide(real, methods, args.boot))
        else:
            notes.append("Real-repository table skipped: it needs a trained model.")

    if args.real_teams and "full" in models:
        from fairshare_ml.scoring.net import load_model
        teams = evaluation.load_rated_teams(args.real_teams)
        runs = [evaluation.leave_one_team_out(load_model(d), teams) for d in models["full"]]
        mean = pd.concat(runs).groupby("team", as_index=False).mean()
        summary = evaluation.loto_summary(mean, args.boot)
        tables["peer"] = (f"Peer agreement, leave one team out ({len(teams)} teams; error, lower is better)",
                          summary.round(3))
    else:
        notes.append("Peer agreement table not produced: it needs --real-teams and a 'full' model.")

    parts = ["# Paper tables", "\n".join(f"- {n}" for n in notes)]
    for name, (title, table) in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
        parts.append(paper_tables.to_markdown(title, table))
    text = "\n\n".join(parts) + "\n"
    (out / "tables.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
