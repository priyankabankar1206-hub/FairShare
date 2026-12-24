"""
Golden repositories (plan section 9.3): five small simulated teams with their expected scores.

Any model change that moves the expected scores by more than TOLERANCE must come with a written reason:

    python -m fairshare_ml.golden --update --reason "why the scores moved"

writes the new tests/golden/expected.json and appends the reason to tests/golden/history.jsonl.
python -m fairshare_ml.golden --samples samples  also writes, for the backend team, one folder per golden team with a
real git repository, request.json (to send) and response.json (what comes back): ready-made integration fixtures.
"""
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from fairshare_ml.benchmark.reposim import members_for, simulate, write_repo
from fairshare_ml.benchmark.reviews import pull_requests_for, reviews_for

TOLERANCE = 0.02
GOLDEN_DIR = Path(__file__).resolve().parents[1] / "tests" / "golden"
GOLDEN_TEAMS = {
    "balanced_four": {"profiles": ["steady", "steady", "steady", "steady"], "seed": 101, "weeks": 6},
    "lifter_and_free_rider": {"profiles": ["heavy_lifter", "steady", "free_rider"], "seed": 102, "weeks": 6},
    "gamer_in_team": {"profiles": ["steady", "gamer", "steady", "reviewer"], "seed": 103, "weeks": 6},
    "reviewer_and_tester": {"profiles": ["steady", "reviewer", "tester", "heavy_lifter"], "seed": 104, "weeks": 6},
    "late_starter": {"profiles": ["steady", "late_starter", "steady"], "seed": 105, "weeks": 8},
}


def golden_request(name: str, folder) -> dict:
    """Write golden team `name` as a git repository inside `folder` and return its request (with reviews and pull requests)."""
    spec = GOLDEN_TEAMS[name]
    sim = simulate(spec["profiles"], spec["seed"], weeks=spec["weeks"])
    repo = str(write_repo(sim, Path(folder) / name))
    return {"team_id": name, "repo_path": repo, "members": members_for(sim), "reviews": reviews_for(sim),
            "pull_requests": pull_requests_for(sim, repo)}


def golden_results(folder, analyze=None) -> dict:
    """{team name: response} for all golden teams, analysed with `analyze` (default: service.analyze)."""
    if analyze is None:
        from fairshare_ml import service
        analyze = service.analyze
    return {name: analyze(golden_request(name, folder)) for name in GOLDEN_TEAMS}


def expected_path(directory=None) -> Path:
    return Path(directory or GOLDEN_DIR) / "expected.json"


def load_expected(directory=None) -> dict:
    return json.loads(expected_path(directory).read_text(encoding="utf-8"))


def compare(results: dict, expected: dict, tolerance: float = TOLERANCE) -> list[str]:
    """Differences between new results and the expected ones, as sentences ([] when they agree within tolerance)."""
    problems = []
    for name, want in expected["teams"].items():
        got = results.get(name)
        if got is None:
            problems.append(f"{name}: no result")
            continue
        if got["model_version"] != want["model_version"]:
            problems.append(f"{name}: model_version {got['model_version']} (expected {want['model_version']})")
        if got["warnings"] != want["warnings"]:
            problems.append(f"{name}: warnings {got['warnings']} (expected {want['warnings']})")
        if got["imbalance"]["label"] != want["imbalance"]["label"] or abs(got["imbalance"]["gini"] - want["imbalance"]["gini"]) > tolerance:
            problems.append(f"{name}: imbalance {got['imbalance']} (expected {want['imbalance']})")
        for g, w in zip(got["members"], want["members"]):
            who = f"{name}/{w['member_id']}"
            if g["member_id"] != w["member_id"]:
                problems.append(f"{who}: member order changed")
            if abs(g["share"] - w["share"]) > tolerance:
                problems.append(f"{who}: share {g['share']:.3f} (expected {w['share']:.3f})")
            for facet, value in w["facets"].items():
                if abs(g["facets"][facet] - value) > tolerance:
                    problems.append(f"{who}: facet {facet} {g['facets'][facet]:.3f} (expected {value:.3f})")
            if g["flags"] != w["flags"]:
                problems.append(f"{who}: flags {g['flags']} (expected {w['flags']})")
    return problems


def update_expected(reason: str, folder=None, directory=None, analyze=None) -> Path:
    """Recompute the golden results and save them as the new expected ones, recording `reason` (required)."""
    if not reason or not reason.strip():
        raise ValueError("a written reason is required to change the golden scores")
    directory = Path(directory or GOLDEN_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        results = golden_results(folder or tmp, analyze)
    path = expected_path(directory)
    path.write_text(json.dumps({"tolerance": TOLERANCE, "teams": results}, indent=1) + "\n", encoding="utf-8")
    versions = sorted({r["model_version"] for r in results.values()})
    with (directory / "history.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "reason": reason.strip(), "model_versions": versions}) + "\n")
    return path


def write_samples(out_dir, analyze=None) -> list[Path]:
    """
    For each golden team write <out_dir>/<name>/{repo/, request.json, response.json}. request.json has a relative
    repo_path ('repo'): replace it with the absolute path of the folder before sending.
    """
    if analyze is None:
        from fairshare_ml import service
        analyze = service.analyze
    out = Path(out_dir)
    written = []
    for name in GOLDEN_TEAMS:
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        request = golden_request(name, folder)                # the repository is written to <folder>/<name>
        (folder / name).rename(folder / "repo")
        request["repo_path"] = str(folder / "repo")
        response = analyze(request)
        sent = {**request, "repo_path": "repo"}
        (folder / "request.json").write_text(json.dumps(sent, indent=1) + "\n", encoding="utf-8")
        (folder / "response.json").write_text(json.dumps(response, indent=1) + "\n", encoding="utf-8")
        written.append(folder)
    return written


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--update"] and "--reason" in args:
        print("wrote", update_expected(args[args.index("--reason") + 1]))
    elif args[:1] == ["--samples"] and len(args) > 1:
        print("wrote", *write_samples(args[1]), sep="\n  ")
    else:
        sys.exit('usage: python -m fairshare_ml.golden --update --reason "why"   |   --samples FOLDER')
