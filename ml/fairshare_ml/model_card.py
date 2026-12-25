"""
The model card: how scores are made and what they cannot see (a required page of the product).

    card = build_model_card(service.model_info())     # a dict the app can render
    print(render_markdown(card))                       # or the same as Markdown text

Only statements that are true of the code and of the tests that have been run go in here. Update VALIDATION when
real-team evidence exists. Measured numbers are never typed in: write_model_card.py copies them from the output
of run_benchmark.py into <model folder>/results.json (a trained model) or fairshare_ml/measured_results.json (Lite).
"""
import csv
import json
from pathlib import Path

LITE_RESULTS = Path(__file__).with_name("measured_results.json")
LITE_METHOD = "B7 FairShare-Lite"
# benchmark table -> heading on the card
RESULT_TABLES = {"gaming": "Gaming: mean share movement on simulated teams (lower is better)",
                 "genuine": "Real work added or removed on simulated teams",
                 "mined": "Gaming on real open-source repositories"}


def read_results(results_dir, method: str) -> dict:
    """
    {"method", "teams", "tables": {name: {column: text}}, "peer": rows or None} for one method, copied
    from the files run_benchmark.py wrote. ValueError if the folder has no row for that method.
    """
    folder = Path(results_dir)

    def rows(name):
        path = folder / f"{name}.csv"
        if not path.exists():
            return []
        with path.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    tables, seen = {}, set()
    for name in RESULT_TABLES:
        for row in rows(name):
            seen.add(row["method"])
            if row["method"] == method:
                tables[name] = {k: v for k, v in row.items() if k != "method"}
    if "gaming" not in tables:
        raise ValueError(f"no results for {method!r} in {folder}; methods there: {sorted(seen)}")
    teams = len({row["team"] for row in rows("rows")})
    peer = rows("peer") if method != LITE_METHOD else []
    return {"method": method, "teams": teams, "tables": tables, "peer": peer or None}


def _results_for(info: dict, net: bool) -> dict | None:
    if net and not info.get("model_dir"):
        return None
    path = Path(info["model_dir"]) / "results.json" if net else LITE_RESULTS
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
NOTICE = "FairShare supports a human decision. A score is never a mark, and every score comes with an explanation a person can check."

LIMITS = [
    "Non-code work (design, meetings, project management, mentoring) is not measured automatically; it can only enter through the manual log with an evidence link.",
    "Code written by an AI assistant can look like real work and is not detected.",
    "Pair programming or one person committing for two is credited to the committer.",
    "Work in other languages than Python, Java, JavaScript and TypeScript is only counted as lines, not as complexity.",
    "Commits that sit on side branches of a pull-request-merge workflow are credited as the merge commit by whoever merged it; squash or rebase workflows are credited correctly.",
    "Identity: commits are matched to people by e-mail address; an unlisted address is reported as 'unmapped_authors' and ignored.",
    "Small teams and short projects give noisy shares: with fewer than 2 counted commits no score is given ('insufficient_data').",
    "The imbalance labels (balanced, watch, at risk) use placeholder thresholds (Gini 0.25 and 0.40) that have not been calibrated on real teams.",
    "Git history and peer ratings disagree in earlier studies, so a score should be read as evidence about the repository, not as a measure of effort or ability.",
]

VALIDATION = {
    "real_student_teams": "Not yet. The scores have not been compared with peer ratings or instructor judgements of real teams.",
    "simulated_teams": "Tested on simulated teams with known effort (RepoSim) and on a few open-source repositories as smoke checks.",
    "gaming_tests": (
        "FairShare-Lite was tested against eight gaming moves on a simulated team. Splitting commits, comment padding, renaming, "
        "committing generated files and committing then reverting left the gamer's share unchanged (within 0.01). "
        "Dumping unused code raised it by about 0.19 and copying files by about 0.13: these two are known weaknesses of Lite."
    ),
}

LITE_STEPS = [
    "The history is cleaned: merge commits, bots, generated or vendored files, commits that only change whitespace, comments or names, and copied functions are set aside and shown openly as flags.",
    "Each remaining commit is described by how much the complexity of the code changed and how much of what it wrote still exists in the final code (git blame, looking through formatting and renaming commits).",
    "A person's points are the sum of those, plus points for tests and documentation, and, when review data is available, for reviews they wrote and for working with teammates.",
    "Shares are each person's part of the team's total points.",
]

NET_STEPS = [
    "The same cleaned history becomes a graph of people, commits, files, pull requests and issues, with who wrote, changed, reviewed and edited the same files as the links.",
    "A graph transformer reads the graph. Developers carry no name, e-mail or past score, so it sees what a person did and never who they are.",
    "It was trained with rules rather than answers: shares must not move when a person games the history (splitting commits, formatting, renaming, copying, dumping unused code) and must rise when real work is added.",
    "Five facet scores (code, review, testing, documentation, coordination) are combined into a share per person; shares add up to 1.",
]


def build_model_card(info: dict) -> dict:
    """The card for the running model; `info` is service.model_info()."""
    net = info.get("kind") == "net" and info.get("available")
    card = {
        "title": "FairShare model card",
        "model_version": info.get("model_version"),
        "kind": "FairShare-Net (graph transformer)" if net else "FairShare-Lite (rule-based)",
        "notice": NOTICE,
        "purpose": "Estimate each team member's share of the team's software contribution, with a reason for every score and an early warning when work is becoming unbalanced.",
        "inputs": ["The Git history of the team's repository (read-only)", "Optionally: pull requests, reviews and issues from the GitHub API", "The list of team members and their e-mail addresses"],
        "how_scores_are_made": NET_STEPS if net else LITE_STEPS,
        "outputs": ["A share per member (adding up to 1)", "Five facet scores", "Flags shown openly (duplicated code, generated files, whitespace-or-rename-only commits, split commits, rubber-stamp reviews)", "The commits and reviews that matter most, each with a plain reason", "A team imbalance label"],
        "limits": list(LIMITS),
        "validation": dict(VALIDATION),
    }
    if net:
        card["training"] = {
            "model_type": info.get("model_type"), "examples_for_training": info.get("n_train"), "examples_for_validation": info.get("n_val"),
            "data": "Simulated repositories with known effort and their gamed copies" + (" and open-source repositories" if info.get("n_train_mined") else ""),
            "uses_code_change_vectors": bool(info.get("semantic_dim")),
        }
        if info.get("n_real_teams"):
            card["training"]["real_teams_for_fine_tuning"] = info["n_real_teams"]
            card["limits"].append("The model was fine-tuned on a small number of real student teams and may not fit other courses.")
        else:
            card["limits"].append("The model was trained without real student teams; its agreement with real student teams has not been measured.")
    else:
        card["limits"].append("FairShare-Lite counts unused code and copies of very small functions as work; the trained model is meant to remove this weakness.")
    results = _results_for(info, bool(net))
    if results:
        card["results"] = results
        if results.get("peer"):
            card["validation"]["real_student_teams"] = "Compared with peer ratings; see Measured results below."
    return card


def render_markdown(card: dict) -> str:
    """The card as Markdown text."""
    lines = [f"# {card['title']}", "", f"**Model:** {card['kind']} ({card['model_version']})", "", f"> {card['notice']}", "", "## Purpose", card["purpose"], ""]
    for heading, key in (("Inputs", "inputs"), ("How scores are made", "how_scores_are_made"), ("Outputs", "outputs"), ("Known limits", "limits")):
        lines += [f"## {heading}", *[f"- {item}" for item in card[key]], ""]
    if "training" in card:
        lines += ["## Training", *[f"- {k.replace('_', ' ')}: {v}" for k, v in card["training"].items()], ""]
    lines += ["## Validation status", *[f"- **{k.replace('_', ' ')}:** {v}" for k, v in card["validation"].items()], ""]
    if "results" in card:
        results = card["results"]
        lines += ["## Measured results", f"{results['method']}, {results['teams']} simulated test teams. "
                  "Intervals are 95% bootstrap over teams.", ""]
        for name, values in results["tables"].items():
            lines += [f"### {RESULT_TABLES[name]}", *[f"- {k}: {v}" for k, v in values.items()], ""]
        if results.get("peer"):
            lines += ["### Agreement with peer ratings (error, lower is better)",
                      *[f"- {r['scorer']}: {r['error']} (95% interval {r['low']} to {r['high']})" for r in results["peer"]], ""]
    return "\n".join(lines)
