"""
Losses for FairShare-Net (section 5.5). All take share vectors (one entry per person, adding up to 1).

  L = w_inv * L_inv + w_sens * L_sens + w_peer * L_peer + w_truth * L_truth + w_rem * L_rem

L_inv    invariance: shares on a gaming-transformed copy must match shares on the original,
         mean over the transforms of KL(s(G) || s(t(G))).
L_sens   sensitivity: after real work is injected for person d, their share must rise by at least
         the margin: max(0, m - (s_d(G+) - s_d(G))).
L_rem    removal (the mirror of L_sens): after a person's substantive commits are removed, their share
         must fall by at least the margin: max(0, m - (s_d(G) - s_d(G-))).
L_peer   KL(peer shares || model shares), for fine-tuning on consented real teams. Weight 0 at first.
L_truth  KL(RepoSim effort shares || model shares). Not in the original plan: it is the anchor that
         makes the "baseline B9" (no invariance, no sensitivity) trainable, and an optional extra
         for the main model. It teaches our own definition of work, so it proves robustness, not
         real-world accuracy.
"""
from dataclasses import dataclass

import torch

EPS = 1e-8


def normalise(values: torch.Tensor) -> torch.Tensor:
    """Non-negative vector scaled to add up to 1."""
    values = values.clamp_min(0)
    return values / values.sum().clamp_min(EPS)


def kl_divergence(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """KL(p || q) = sum p * (log p - log q), with both clamped away from 0."""
    p, q = p.clamp_min(EPS), q.clamp_min(EPS)
    return (p * (p.log() - q.log())).sum()


def invariance_loss(base: torch.Tensor, gamed: list) -> torch.Tensor:
    """Mean over the gamed copies of KL(base || copy). Zero when there are none."""
    if not gamed:
        return base.new_zeros(())
    return torch.stack([kl_divergence(base, copy) for copy in gamed]).mean()


def sensitivity_loss(base: torch.Tensor, plus: torch.Tensor, person: int, margin: float) -> torch.Tensor:
    """max(0, margin - (plus[person] - base[person]))."""
    return torch.relu(margin - (plus[person] - base[person]))


def removal_loss(base: torch.Tensor, minus: torch.Tensor, person: int, margin: float) -> torch.Tensor:
    """max(0, margin - (base[person] - minus[person])): removing work must lower the person's share."""
    return torch.relu(margin - (base[person] - minus[person]))


def peer_loss(share: torch.Tensor, peer: torch.Tensor) -> torch.Tensor:
    """KL(peer || share); peer is rescaled to add up to 1."""
    return kl_divergence(normalise(peer), share)


@dataclass
class LossWeights:
    """Defaults follow the plan: invariance 1, sensitivity 1, peer 0 (turn on as a separate experiment)."""

    invariance: float = 1.0
    sensitivity: float = 1.0
    peer: float = 0.0
    truth: float = 0.0
    removal: float = 1.0


def total_loss(
    base: torch.Tensor,
    gamed: list,
    plus: torch.Tensor | None,
    person: int | None,
    weights: LossWeights,
    margin: float = 0.05,
    truth: torch.Tensor | None = None,
    peer: torch.Tensor | None = None,
    minus: torch.Tensor | None = None,
    person_minus: int | None = None,
):
    """
    Combine the parts. Returns (total tensor, {part name: float}) where the dict holds each part
    before weighting. A part whose input is missing (no gamed copies, no plus graph, no minus graph,
    no truth, no peer shares) counts as 0. minus / person_minus: shares of the graph with that
    person's substantive commits removed, and who it was.
    """
    parts = {
        "invariance": invariance_loss(base, gamed),
        "sensitivity": sensitivity_loss(base, plus, person, margin) if plus is not None else base.new_zeros(()),
        "truth": kl_divergence(normalise(truth), base) if truth is not None else base.new_zeros(()),
        "peer": peer_loss(base, peer) if peer is not None else base.new_zeros(()),
        "removal": removal_loss(base, minus, person_minus, margin) if minus is not None else base.new_zeros(()),
    }
    total = sum(getattr(weights, name) * value for name, value in parts.items())
    return total, {name: float(value.detach()) for name, value in parts.items()}
