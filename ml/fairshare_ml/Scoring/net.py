"""
FairShare-Net (section 5.5): a graph transformer that turns a repository graph into a share of the
team's contribution for every person. Needs torch and torch_geometric.

    model = FairShareNet()
    out = model(graph.to_heterodata())     # graph from graph_builder.build_graph
    out["share"]                           # one share per developer, adding up to 1

Steps inside, in order:
 1. Input layer: one linear layer per node type maps its features to `hidden` (64) numbers.
    Commit and pull-request nodes (and issues) also get a learned embedding of their week number
    added (the first version of the temporal encoding; HGTConv has no relative time encoding).
 2. Two heterogeneous graph transformer layers (HGTConv, 4 heads, dropout 0.2). Every edge also
    runs backwards (rev_<name>), so developers hear from their commits, files, and reviews.
 3. Five small networks, one per facet (code, review, testing, docs, coordination), turn each
    developer's final vector into a non-negative score.
 4. A learned positive weight per facet gives one raw score per person; dividing by the team total
    gives shares that add up to 1.

Developers carry no identity (their input is a constant), so the model sees what a person did and
never who they are: renaming people only reorders the outputs.
"""
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import HGTConv, SAGEConv

from fairshare_ml.graph.graph_builder import EDGE_TYPES, NODE_FEATURES, NODE_TYPES

FACETS = ("code", "review", "testing", "docs", "coordination")
WEEK_TYPES = ("commit", "pull_request", "issue")
EPS = 1e-8


def with_reverse_edges(edge_types) -> list:
    """Edge types plus their reverses (d, 'rev_<name>', s). Same-type edges are only reversed for depends_on."""
    out = list(edge_types)
    for s, name, d in edge_types:
        if s != d or name == "depends_on":
            out.append((d, f"rev_{name}", s))
    return out


MODEL_EDGE_TYPES = with_reverse_edges(EDGE_TYPES)


@dataclass
class NetConfig:
    """Model size and options. semantic_dim > 0 adds code-change vectors (graph.semantic) to commits."""

    hidden: int = 64
    heads: int = 4
    layers: int = 2
    dropout: float = 0.2
    semantic_dim: int = 0
    facet_hidden: int = 32
    max_week: int = 64
    use_week: bool = True     # False: no week embedding (an ablation)


class FairShareNet(nn.Module):
    """See the module docstring."""

    MODEL_TYPE = "hgt"

    def __init__(self, config: NetConfig | None = None):
        super().__init__()
        self.config = config or NetConfig()
        c = self.config
        sizes = {t: len(NODE_FEATURES[t]) for t in NODE_TYPES}
        sizes["commit"] += c.semantic_dim
        self.input = nn.ModuleDict({t: nn.Linear(n, c.hidden) for t, n in sizes.items()})
        self.week = nn.Embedding(c.max_week + 1, c.hidden)
        metadata = (list(NODE_TYPES), list(MODEL_EDGE_TYPES))
        self.convs = nn.ModuleList([HGTConv(c.hidden, c.hidden, metadata, c.heads) for _ in range(c.layers)])
        self.dropout = nn.Dropout(c.dropout)
        self.facet_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(c.hidden, c.facet_hidden), nn.ReLU(), nn.Linear(c.facet_hidden, 1))
            for _ in FACETS
        ])
        # softplus(log(e - 1)) = 1, so every facet starts with weight 1
        self.facet_weight = nn.Parameter(torch.full((len(FACETS),), math.log(math.e - 1)))

    # ------------------------------------------------------------------------------ forward

    def _inputs(self, data) -> dict:
        x_dict = {}
        for node_type in NODE_TYPES:
            features = data[node_type].x
            if node_type == "commit" and self.config.semantic_dim:
                semantic = data["commit"].semantic
                if semantic.shape[1] != self.config.semantic_dim:
                    raise ValueError(f"commits carry {semantic.shape[1]}-number vectors, "
                                     f"the model expects {self.config.semantic_dim}")
                # stored vectors have length 1; scale them so each number is about as big as the other inputs
                features = torch.cat([features, semantic * math.sqrt(semantic.shape[1])], dim=1)
            h = self.input[node_type](features)
            if self.config.use_week and node_type in WEEK_TYPES and h.shape[0]:
                h = h + self.week(data[node_type].week.clamp(0, self.config.max_week))
            x_dict[node_type] = h
        return x_dict

    @staticmethod
    def _edges(data) -> dict:
        edges = {}
        for edge_type in EDGE_TYPES:
            index = data[edge_type].edge_index
            if index.shape[1] == 0:
                continue
            edges[edge_type] = index
            source, name, target = edge_type
            if source != target or name == "depends_on":
                edges[(target, f"rev_{name}", source)] = index.flip(0)
        return edges

    def forward(self, data) -> dict:
        """
        data: a HeteroData from RepoGraph.to_heterodata() (one team).

        Returns a dict of tensors, one row per developer in graph order:
          share       (D,)   shares of the team, adding up to 1
          raw         (D,)   weighted sum of the facet scores before normalising
          facets      (D, 5) non-negative facet scores (FACETS order)
          facet_share (D, 5) each person's part of the team's total in every facet
          embedding   (D, hidden) the developer vectors after the graph layers
        """
        c = self.config
        x_dict = self._inputs(data)
        edges = self._edges(data)
        if edges:
            for conv in self.convs:
                out = conv(x_dict, edges)
                x_dict = {
                    t: self.dropout(F.relu(out[t])) if out.get(t) is not None else x_dict[t] for t in NODE_TYPES
                }
        return facet_outputs(x_dict["developer"], self.facet_heads, self.facet_weight)


def facet_outputs(embedding: torch.Tensor, facet_heads, facet_weight: torch.Tensor) -> dict:
    """Steps 3 and 4 of the model (shared by every variant): facet scores, weighted sum, shares."""
    if embedding.shape[0] == 0:
        empty = embedding.new_zeros((0,))
        return {"share": empty, "raw": empty, "embedding": embedding,
                "facets": embedding.new_zeros((0, len(FACETS))), "facet_share": embedding.new_zeros((0, len(FACETS)))}
    facets = torch.cat([F.softplus(head(embedding)) for head in facet_heads], dim=1)
    raw = (facets * F.softplus(facet_weight)).sum(dim=1)
    padded = raw + EPS
    return {
        "share": padded / padded.sum(),
        "raw": raw,
        "facets": facets,
        "facet_share": facets / (facets.sum(dim=0, keepdim=True) + EPS),
        "embedding": embedding,
    }


class GraphSAGEBaseline(nn.Module):
    """
    Baseline B8: GraphSAGE on the same graph with node types ignored.

    Every node, whatever its type, is zero-padded to one width and passed through one shared linear
    layer; all edges (both ways) are merged into a single untyped edge set; GraphSAGE layers (mean
    aggregation) follow. No week embedding (it would depend on the node type). The facet heads and
    the normalisation are exactly those of FairShareNet, so outputs and training are identical.
    """

    MODEL_TYPE = "sage"

    def __init__(self, config: NetConfig | None = None):
        super().__init__()
        self.config = config or NetConfig()
        c = self.config
        sizes = {t: len(NODE_FEATURES[t]) for t in NODE_TYPES}
        sizes["commit"] += c.semantic_dim
        self.width = max(sizes.values())
        self.input = nn.Linear(self.width, c.hidden)
        self.convs = nn.ModuleList([SAGEConv(c.hidden, c.hidden) for _ in range(c.layers)])
        self.dropout = nn.Dropout(c.dropout)
        self.facet_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(c.hidden, c.facet_hidden), nn.ReLU(), nn.Linear(c.facet_hidden, 1))
            for _ in FACETS
        ])
        self.facet_weight = nn.Parameter(torch.full((len(FACETS),), math.log(math.e - 1)))

    def forward(self, data) -> dict:
        """Same input and output as FairShareNet.forward."""
        pieces, offsets, total = [], {}, 0
        for node_type in NODE_TYPES:
            features = data[node_type].x
            if node_type == "commit" and self.config.semantic_dim:
                semantic = data["commit"].semantic
                if semantic.shape[1] != self.config.semantic_dim:
                    raise ValueError(f"commits carry {semantic.shape[1]}-number vectors, "
                                     f"the model expects {self.config.semantic_dim}")
                features = torch.cat([features, semantic * math.sqrt(semantic.shape[1])], dim=1)
            pieces.append(F.pad(features, (0, self.width - features.shape[1])))
            offsets[node_type] = total
            total += features.shape[0]
        x = self.input(torch.cat(pieces, dim=0))

        directed = []
        for edge_type in EDGE_TYPES:
            index = data[edge_type].edge_index
            if index.shape[1]:
                source, _, target = edge_type
                directed.append(torch.stack([index[0] + offsets[source], index[1] + offsets[target]]))
        if directed:
            forward = torch.cat(directed, dim=1)
            edges = torch.cat([forward, forward.flip(0)], dim=1)
            for conv in self.convs:
                x = self.dropout(F.relu(conv(x, edges)))
        start, count = offsets["developer"], data["developer"].x.shape[0]
        return facet_outputs(x[start:start + count], self.facet_heads, self.facet_weight)


# ------------------------------------------------------------------------------- using a model

def score_graph(model: FairShareNet, graph) -> dict:
    """
    Run a trained model on a RepoGraph without training behaviour (no dropout, no gradients).

    Returns {"member_ids", "share", "facets", "facet_share"} with plain lists, in graph order.
    """
    model.eval()
    with torch.no_grad():
        out = model(graph.to_heterodata())
    return {
        "member_ids": list(graph.node_ids["developer"]),
        "share": out["share"].tolist(),
        "facets": dict(zip(FACETS, out["facets"].T.tolist())),
        "facet_share": dict(zip(FACETS, out["facet_share"].T.tolist())),
    }


def save_model(model: FairShareNet, directory, extra: dict | None = None) -> Path:
    """
    Save weights and settings in `directory` (model.pt, config.json). Never overwrites: a released
    model version must stay as it was, so an existing model.pt raises FileExistsError.
    """
    directory = Path(directory)
    if (directory / "model.pt").exists():
        raise FileExistsError(f"{directory} already holds a model; use a new model_version folder")
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), directory / "model.pt")
    model_type = getattr(model, "MODEL_TYPE", "hgt")
    (directory / "config.json").write_text(json.dumps({"net": asdict(model.config), "model_type": model_type, **(extra or {})}, indent=1))
    return directory


def load_model(directory):
    """A FairShareNet or GraphSAGEBaseline saved by save_model, in evaluation mode."""
    directory = Path(directory)
    saved = json.loads((directory / "config.json").read_text())
    config = NetConfig(**saved["net"])
    model = GraphSAGEBaseline(config) if saved.get("model_type") == "sage" else FairShareNet(config)
    model.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True))
    return model.eval()
