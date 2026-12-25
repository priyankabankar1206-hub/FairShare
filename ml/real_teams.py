"""
  python real_teams.py add request.json ratings.csv data/real_teams      # once per consented team
  python real_teams.py finetune models/net-0.1 data/real_teams models/net-0.2
  python real_teams.py evidence models/net-0.1 data/corpus_test results/evidence
"""
import argparse
import json
from pathlib import Path

from fairshare_ml.scoring import real_teams


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add")
    add.add_argument("request")
    add.add_argument("ratings")
    add.add_argument("out")
    add.add_argument("--encoder", help="only if the model uses code-change vectors")
    tune = commands.add_parser("finetune")
    tune.add_argument("model")
    tune.add_argument("teams")
    tune.add_argument("out")
    tune.add_argument("--epochs", type=int, default=20)
    check = commands.add_parser("evidence")
    check.add_argument("model")
    check.add_argument("corpus")
    check.add_argument("out")
    check.add_argument("--max-teams", type=int, default=30)
    args = parser.parse_args(argv)

    if args.command == "add":
        request = json.loads(Path(args.request).read_text(encoding="utf-8-sig"))
        print(f"wrote {real_teams.make_rated_team(request, args.ratings, args.out, args.encoder)}")
    elif args.command == "finetune":
        n = real_teams.finetune_and_save(args.model, args.teams, args.out, args.epochs)
        print(f"fine-tuned on {n} teams, saved to {args.out}")
    else:
        rows = real_teams.check_evidence(args.model, args.corpus, max_teams=args.max_teams)
        if rows.empty:
            parser.error("no member had enough items to check")
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        rows.to_csv(out / "evidence_members.csv", index=False)
        summary = real_teams.evidence_summary(rows)
        summary.to_csv(out / "evidence_summary.csv", index=False)
        print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
