"""
Run baselines B1-B7 on one real repository and print the shares.

    python run_baselines.py path\to\repo [--top 6] [--csv out.csv]

Members are the `--top` biggest authors by commit count. People are merged by author name
(a real repository uses several e-mails per person); bots are left out. This is a quick check on a
real history, not the product's identity mapping.
"""
import argparse
from fairshare_ml.corpus.members import members_from_history  # noqa: F401  (also used by the tests)
from fairshare_ml.scoring.baseline_suite import BASELINES, compute_all


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("repo")
    parser.add_argument("--top", type=int, default=6)
    parser.add_argument("--csv")
    args = parser.parse_args()
    members = members_from_history(args.repo, args.top)
    table = compute_all({"team_id": "real", "repo_path": args.repo, "members": members})
    print(f"{len(members)} members, Lite version {table.attrs['model_version']}\n")
    print((table * 100).round(1).to_string())
    print("\nB1..B7:", {k: v for k, v in BASELINES.items()})
    if args.csv:
        table.to_csv(args.csv)


if __name__ == "__main__":
    main()
