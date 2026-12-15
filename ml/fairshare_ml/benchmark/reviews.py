"""Turn a simulation's reviews into the `reviews` list that analyze_repository accepts."""
from fairshare_ml.benchmark.reposim import Simulation


def reviews_for(sim: Simulation) -> list[dict]:
    """
    One review dict per simulated review (pr = index of the reviewed commit).

    Comments are 1 to 3, chosen from the commit index so the output is always the same.
    Reviewer and author use the member ids from reposim.members_for ('m_<index>').
    """
    return [
        {
            "pr": r["commit"],
            "reviewer": f"m_{r['reviewer']}",
            "author": f"m_{r['author']}",
            "comments": 1 + r["commit"] % 3,
            "state": "approved",
        }
        for r in sim.reviews
    ]
