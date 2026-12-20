"""Usage: python scripts_build_corpus.py START END [WEEKS]   -> writes data/early_warning/team_<i>.json for i in [START, END)
Resumable: teams that already exist are skipped. Uses every CPU core."""
import json, os, random, sys
from concurrent.futures import ProcessPoolExecutor
from fairshare_ml.early_warning.simulate_teams import make_team_snapshots, random_team

WEEKS = int(sys.argv[3]) if len(sys.argv) > 3 else 12
FOLDER = os.environ.get("EW_DIR", "data/early_warning")

def build(i):
    path = f"{FOLDER}/team_{i}.json"
    if os.path.exists(path):
        return i
    rng = random.Random(1000 + i)
    profiles, seed = random_team(rng), rng.randrange(10**6)
    snaps = make_team_snapshots(profiles, seed, WEEKS)
    json.dump({"profiles": profiles, "seed": seed, "snapshots": snaps}, open(path, "w"))
    return i

if __name__ == "__main__":
    os.makedirs(FOLDER, exist_ok=True)
    a, b = int(sys.argv[1]), int(sys.argv[2])
    if (os.cpu_count() or 1) == 1:
        print([build(i) for i in range(a, b)])
    else:
        with ProcessPoolExecutor() as pool:
            print(list(pool.map(build, range(a, b))))
