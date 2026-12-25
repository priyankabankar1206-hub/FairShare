"""
Which commits and reviews the trained model relied on for one member's share (section 5.9).

Two methods, both for FairShare-Net (HGT) models:

  attention - the attention the last graph layer puts on each "my commit" / "my review" edge into the
              developer, averaged over heads. Fast. It shows where the model looked, not what
              changed the score.
  explainer - GNNExplainer-style: learn a mask in (0, 1) on those edges that keeps the member's share
              unchanged while switching off as much as possible. An edge that is needed keeps a high
              value. Slower (`steps` forward/backward passes per member). This is our own small
              implementation of the method, not torch_geometric.explain.

fidelity() tests a ranking: removing the top items should move the share more than removing random ones.
An untrained model gives rankings that mean nothing.
"""
import contextlib
import math
import random

import torch
from torch_geometric.utils import softmax

from fairshare_ml.scoring.net import FairShareNet

METHODS = ("attention", "explainer")
# reversed edges: what flows INTO a developer, and the item key prefix
ITEM_EDGES = {("commit", "rev_authored", "developer"): "", ("pull_request", "rev_reviewed", "developer"): "pr:"}


def _layout(model, data) -> dict:
    """{item edge type: (first position, edge_index)} in the edge list each HGT layer works on."""
    layout, start = {}, 0
    for edge_type, index in model._edges(data).items():
        if edge_type in ITEM_EDGES:
            layout[edge_type] = (start, index)
        start += index.shape[1]
    return layout


@contextlib.contextmanager
def _hooked(model, hook):
    handles = [conv.register_message_forward_hook(hook) for conv in model.convs]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def _items(graph, layout) -> dict:
    """{member index: [(item key, position in the edge list)]}."""
    found: dict = {}
    for edge_type, (start, index) in layout.items():
        ids = graph.node_ids[edge_type[0]]
        for k, (source, developer) in enumerate(index.t().tolist()):
            found.setdefault(developer, []).append((ITEM_EDGES[edge_type] + ids[source], start + k))
    return found


def _forward_scaled(model, data, positions, values) -> torch.Tensor:
    """Shares when the messages on the given edges are multiplied by values (in every layer)."""
    def hook(module, inputs, output):
        scale = output.new_ones(output.shape[0]).index_put((positions,), values)
        return output * scale.unsqueeze(1)

    with _hooked(model, hook):
        return model(data)["share"]


def _attention(model, data) -> torch.Tensor:
    """Attention (mean over heads) of every edge in the last layer."""
    seen = []

    def hook(module, inputs, output):
        args = inputs[0]
        alpha = (args["q_i"] * args["k_j"]).sum(dim=-1) * args["edge_attr"] / math.sqrt(args["q_i"].size(-1))
        seen.append(softmax(alpha, args["index"], args["ptr"], args["size_i"]).mean(dim=1))

    with _hooked(model, hook), torch.no_grad():
        model(data)
    return seen[-1]


def _explain(model, data, member: int, positions, steps: int, lr: float, sparsity: float, entropy: float):
    """The learned mask over one member's item edges."""
    with torch.no_grad():
        target = model(data)["share"][member]
    logits = torch.full((len(positions),), 2.0, requires_grad=True)
    optimiser = torch.optim.Adam([logits], lr=lr)
    for _ in range(steps):
        mask = torch.sigmoid(logits)
        share = _forward_scaled(model, data, positions, mask)[member]
        spread = -(mask * torch.log(mask + 1e-8) + (1 - mask) * torch.log(1 - mask + 1e-8))
        loss = ((share - target) / (target + 1e-8)) ** 2 + sparsity * mask.mean() + entropy * spread.mean()
        optimiser.zero_grad()
        logits.grad = torch.autograd.grad(loss, logits)[0]  # leaves the model's own gradients untouched
        optimiser.step()
    return torch.sigmoid(logits).detach()


def _prepare(model, graph):
    if not isinstance(model, FairShareNet):
        raise ValueError("evidence ranking needs a FairShare-Net (HGT) model")
    model.eval()
    data = graph.to_heterodata()
    return data, _items(graph, _layout(model, data))


def model_importance(model, graph, member_id: str, method: str = "attention", steps: int = 100, lr: float = 0.1,
                     sparsity: float = 0.05, entropy: float = 0.02) -> dict:
    """
    {commit hash or "pr:<number>": importance > 0} for one member's own commits and reviews.
    Values are comparable within one member only. Empty when the member has neither.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    members = list(graph.node_ids["developer"])
    if member_id not in members:
        raise ValueError(f"unknown member_id: {member_id}")
    member = members.index(member_id)
    data, items = _prepare(model, graph)
    mine = items.get(member, [])
    if not mine:
        return {}
    keys = [key for key, _ in mine]
    positions = torch.tensor([position for _, position in mine])
    if method == "attention":
        values = _attention(model, data)[positions]
    else:
        values = _explain(model, data, member, positions, steps, lr, sparsity, entropy)
    return dict(zip(keys, values.tolist()))


def fidelity(model, graph, member_id: str, importance: dict, k: int = 5, draws: int = 20, seed: int = 0) -> dict:
    """
    {"top": |share change| after removing the k most important items, "random": the same for k random
    items (mean of `draws`), "items": how many the member has}. A useful ranking has top > random.
    """
    member = list(graph.node_ids["developer"]).index(member_id)
    data, items = _prepare(model, graph)
    position = dict(items.get(member, []))
    if not position:
        return {"top": 0.0, "random": 0.0, "items": 0}
    k = min(k, len(position))

    def change(keys) -> float:
        chosen = torch.tensor([position[key] for key in keys])
        with torch.no_grad():
            after = _forward_scaled(model, data, chosen, torch.zeros(len(keys)))[member]
            return abs(float(after - model(data)["share"][member]))

    top = sorted(position, key=lambda key: -importance.get(key, 0.0))[:k]
    rng = random.Random(seed)
    others = [change(rng.sample(list(position), k)) for _ in range(draws)]
    return {"top": change(top), "random": sum(others) / len(others), "items": len(position)}
