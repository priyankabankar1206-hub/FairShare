"""Build many RepoSim teams and replay them week by week (training data for the forecaster)."""
import random
import tempfile
from pathlib import Path

from fairshare_ml.benchmark.reposim import members_for, simulate, write_repo
from fairshare_ml.benchmark.reviews import reviews_for
from fairshare_ml.benchmark.sim_config import PROFILES
from fairshare_ml.early_warning.snapshots import replay_weekly

# Teams are mostly 'normal' people, so the 'ends imbalanced' label is not trivially decided by the profile list.
COMMON = ["steady", "steady", "heavy_lifter", "reviewer", "tester"]
RISKY = ["free_rider", "late_starter", "gamer"]


def random_team(rng: random.Random) -> list[str]:
    """3-6 profiles: mostly common ones, each slot has a 35% chance of a risky one."""
    return [rng.choice(RISKY) if rng.random() < 0.35 else rng.choice(COMMON) for _ in range(rng.randint(3, 6))]


def make_team_snapshots(profile_names: list[str], seed: int, weeks: int = 12) -> list[dict]:
    """Simulate one team, write it as a git repository, replay it weekly, clean up."""
    sim = simulate(profile_names, seed, weeks=weeks)
    with tempfile.TemporaryDirectory() as tmp:
        repo = write_repo(sim, Path(tmp) / "repo")
        request = {"team_id": f"sim_{seed}", "repo_path": str(repo), "members": members_for(sim), "reviews": reviews_for(sim)}
        return replay_weekly(request)


def make_corpus(n_teams: int, seed: int = 0, weeks: int = 12) -> list[list[dict]]:
    """n_teams simulated teams, each as a list of weekly snapshots."""
    rng = random.Random(seed)
    assert all(name in PROFILES for name in COMMON + RISKY)
    return [make_team_snapshots(random_team(rng), rng.randrange(10**6), weeks) for _ in range(n_teams)]
