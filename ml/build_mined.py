"""
Clone the mined repositories that will be used and build training examples from them.

  python build_mined.py data/corpus_repos data/mined data/corpus_mined --n 60 --workers 4

Safe to stop and start again. Needs the internet for cloning and black for T2.
"""
import argparse

from fairshare_ml.corpus.miner import clone_accepted, read_corpus
from fairshare_ml.scoring.mined_data import build_mined_corpus, select_repositories


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus_repos", help="folder with corpus_repos.csv and mining_log.jsonl")
    parser.add_argument("clones")
    parser.add_argument("out")
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--max-commits", type=int, default=800)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--encoder", help="for example hf:microsoft/unixcoder-base (same as the simulated corpus)")
    args = parser.parse_args()

    wanted = select_repositories(read_corpus(args.corpus_repos), max_commits=args.max_commits)[: args.n]
    print(f"cloning {len(wanted)} repositories")
    clone_accepted(args.corpus_repos, args.clones, only={row["full_name"] for row in wanted})
    built = build_mined_corpus(args.corpus_repos, args.clones, args.out, n=args.n, max_commits=args.max_commits,
                               workers=args.workers, encoder=args.encoder)
    print(f"{len(built)} examples in {args.out}")


if __name__ == "__main__":
    main()
