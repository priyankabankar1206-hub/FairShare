"""Usage: python scripts_build_corpus.py START END   -> writes data/early_warning/team_<i>.json for i in [START, END)"""
import json, random, sys
from concurrent.futures import ProcessPoolExecutor
from fairshare_ml.early_warning.simulate_teams import make_team_snapshots, random_team

def build(i):
    rng = random.Random(1000 + i)
    profiles, seed = random_team(rng), rng.randrange(10**6)
    snaps = make_team_snapshots(profiles, seed)
    json.dump({"profiles": profiles, "seed": seed, "snapshots": snaps}, open(f"data/early_warning/team_{i}.json", "w"))
    return i

if __name__ == "__main__":
    a, b = int(sys.argv[1]), int(sys.argv[2])
    with ProcessPoolExecutor() as pool:
        print(list(pool.map(build, range(a, b))))
