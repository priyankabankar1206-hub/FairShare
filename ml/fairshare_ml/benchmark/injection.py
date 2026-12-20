"""
Real-work injection (section 5.6): build the 'G+' repository for the sensitivity loss and GWS.

inject_real_work() takes a finished simulation and adds, for one person, the kind of work a
contribution score must reward: a new function with several branches, a test for it, imports of it
from two other files, all merged through a pull request that a teammate reviews. The original
simulation is not changed, and ground_truth() on the result counts the new effort (function
complexity, one test, one review).
"""
import copy
import random

from fairshare_ml.benchmark.reposim import Commit, Func, Simulation, file_path, render_function, simulate
from fairshare_ml.benchmark.sim_config import N_MODULES, SECONDS_PER_WEEK, START_EPOCH

SPACING = 600  # seconds between the injected commits


def _final_files(sim: Simulation) -> dict:
    """The text of every file after the last commit of the simulation."""
    files: dict = {}
    for commit in sim.commits:
        for path, text in commit.changes.items():
            if text is None:
                files.pop(path, None)
            else:
                files[path] = text
    return files


def inject_real_work(
    sim: Simulation, person: int, seed: int = 0, complexity: int = 6, importers: int = 2
) -> Simulation:
    """
    Return a copy of sim in which `person` also did one piece of real work, at the end of the history.

    complexity - cyclomatic complexity of the new function (so complexity - 1 branches)
    importers  - how many existing source files import the new function (its 'reach')

    The reviewer is a random teammate. Raises ValueError for an unknown person, a team of one,
    a complexity below 2, or fewer than `importers` existing source files to import from.
    """
    if not 0 <= person < len(sim.people):
        raise ValueError(f"unknown person: {person}")
    if len(sim.people) < 2:
        raise ValueError("a reviewer is needed, so the team needs at least two people")
    if complexity < 2:
        raise ValueError("complexity must be at least 2 (one branch)")

    rng = random.Random(seed)
    out = copy.deepcopy(sim)
    files = _final_files(out)
    sources = sorted(p for p in files if p.startswith("src/mod_"))
    if len(sources) < importers:
        raise ValueError(f"need {importers} existing source files to import from, found {len(sources)}")

    module = max([N_MODULES - 1] + [f.module for f in out.functions if f.kind == "code"]) + 1
    code = Func(len(out.functions), "code", module, person, complexity)
    test = Func(code.fid + 1, "test", module, person, 1, target=code.fid)
    out.functions += [code, test]

    code_path, test_path = file_path("code", module), file_path("test", module)
    import_line = f"from src.mod_{module} import fn_{code.fid}\n"
    chosen = rng.sample(sources, importers)

    base = max((c.when for c in out.commits), default=0) + 3600
    first = len(out.commits)
    out.commits += [
        Commit(person, base, "Add new feature function", {code_path: render_function(code)}),
        Commit(person, base + SPACING, "Add tests for new feature", {test_path: render_function(test)}),
        Commit(person, base + 2 * SPACING, "Use new feature",
               {path: import_line + files[path] for path in chosen}),
    ]
    reviewer = rng.choice([p.index for p in out.people if p.index != person])
    last = len(out.commits) - 1
    week = (base + 2 * SPACING - START_EPOCH) // SECONDS_PER_WEEK
    out.reviews.append({"reviewer": reviewer, "author": person, "commit": last, "week": week})
    out.pull_requests.append({
        "number": len(out.pull_requests) + 1, "author": person, "reviewers": [reviewer],
        "commits": [first, first + 1, last], "week": week, "merged": True, "review_rounds": 1,
    })
    return out



def remove_real_work(profile_names: list, seed: int, person: int, weeks: int | None = None, fraction: float = 1.0) -> Simulation:
    """
    The mirror of inject_real_work: the same team and events, but `person` makes only
    (1 - fraction) of their substantive commits (code, tests, docs). The result is the 'G-' graph's source.

    Compare it with simulate(profile_names, seed, weeks, independent=True): the base must be made
    with independent=True too, otherwise the two simulations share no events. ground_truth() of the
    result gives the person a smaller share.
    """
    kwargs = {} if weeks is None else {"weeks": weeks}
    return simulate(profile_names, seed, independent=True, omit_person=person, omit_fraction=fraction, **kwargs)
