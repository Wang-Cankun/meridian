"""Macro target distances and the scale they are read in.

The macro force compares distances between patch barycenters on the map with target
distances between patch centroids in the input. Two choices keep that comparison fair
to where the points are:

1. Scale. Both sides are divided by their mass-weighted median over patch pairs, each
   pair weighted by the product of its patch masses. Patches are seeded more densely,
   per point, in sparse regions, so an unweighted median lets a few small outlying
   populations set the scale of the whole map and shrinks the populated middle.

2. Shape. In high dimensions distances concentrate around their median. A uniformly filled
   disc has an exact analytical law of pair distances, and a pair's mass-weighted rank
   assigns it a distance under that law. Blending the plain input distance (on surfaces)
   into the disc-law target (in high dimensions) restores contrast monotonically with zero
   empirical contrast exponent: the rank order of targets is kept, intra-cluster pairs map
   to compact distances, and inter-cluster pairs spread cleanly across the map.

``exponent`` below one then compresses the calibrated target sub-linearly. It opens
crowded hubs surrounded by distant small populations, at a cost in global distance
correlation; one keeps the calibrated target as is.
"""
from __future__ import annotations
import numpy as np
import torch

# Distance s between two uniform points of a disc of unit radius, 0 <= s <= 2:
# F(s) = 1 + (2/pi)(s^2 - 1) acos(s/2) - (s/pi)(1 + s^2/2) sqrt(1 - s^2/4).
_S = np.linspace(0.0, 2.0, 2049)
_CDF = (
    1.0
    + (2.0 / np.pi) * (_S * _S - 1.0) * np.arccos(np.clip(_S / 2.0, -1.0, 1.0))
    - (_S / np.pi) * (1.0 + _S * _S / 2.0) * np.sqrt(np.clip(1.0 - _S * _S / 4.0, 0.0, None))
)
_CDF[0], _CDF[-1] = 0.0, 1.0
_DISC_MEDIAN = float(np.interp(0.5, _CDF, _S))


def weighted_median(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Smallest value at which the cumulative weight reaches half the total."""
    order = torch.argsort(values)
    cum = torch.cumsum(weights[order].double(), 0)
    k = torch.searchsorted(cum, 0.5 * cum[-1]).clamp_max(len(order) - 1)
    return values[order[k]]


_TRIU_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}


def pair_scale_tensor(dist: torch.Tensor, pair_weight: torch.Tensor, floor: float = 1e-9) -> torch.Tensor:
    """Weighted median of upper-triangle entries above ``floor`` returned as a 0-d tensor (no device sync)."""
    m = dist.shape[0]
    if m < 2:
        return dist.new_ones(())
    key = (m, str(dist.device))
    iu = _TRIU_CACHE.get(key)
    if iu is None:
        idx = torch.triu_indices(m, m, 1, device=dist.device)
        iu = (idx[0], idx[1])
        _TRIU_CACHE[key] = iu
    d_flat = dist[iu[0], iu[1]]
    w_flat = pair_weight[iu[0], iu[1]] * (d_flat > floor)
    d_sorted, order = torch.sort(d_flat)
    cum = torch.cumsum(w_flat[order], 0)
    tot = cum[-1]
    k = torch.searchsorted(cum, 0.5 * tot).clamp_max(len(d_sorted) - 1)
    med = d_sorted[k]
    return torch.where(tot > 0.0, med, torch.ones_like(med))


def pair_scale(dist: torch.Tensor, pair_weight: torch.Tensor, floor: float = 1e-9) -> float:
    """Weighted median of the entries of a distance matrix above ``floor``."""
    w = pair_weight * (dist > floor)
    if not bool((w > 0).any()):
        return 1.0
    return float(weighted_median(dist.reshape(-1), w.reshape(-1)))


def macro_target(
    D: torch.Tensor,
    mass: torch.Tensor,
    power: float = 1.0,
    blend: float = 1.0,
    exponent: float = 1.0,
) -> torch.Tensor:
    """Target distances in units of their mass-weighted median.

    D: patch centroid distances. mass: patch masses. power: kept for API compatibility
    (1.0 = pure parameter-free disc law). blend: weight of the disc-law target, 0 on surfaces.
    """
    M = D.shape[0]
    m = mass / mass.mean().clamp_min(1e-12)
    W = m[:, None] * m[None, :]
    W = W - torch.diag(torch.diagonal(W))
    x = (D / max(pair_scale(D, W), 1e-6)).fill_diagonal_(0.0)
    raised = x if power == 1.0 else (x ** power)
    if blend <= 0.0 or M < 3:
        return raised
    iu = torch.triu_indices(M, M, 1, device=D.device)
    d, w = x[iu[0], iu[1]], W[iu[0], iu[1]].double()
    order = torch.argsort(d, stable=True)
    ws = w[order]
    cum = torch.cumsum(ws, 0)
    rank = ((cum - 0.5 * ws) / cum[-1].clamp_min(1e-300)).cpu().numpy()
    law = torch.as_tensor(np.interp(rank, _CDF, _S) / _DISC_MEDIAN, device=D.device, dtype=D.dtype)
    disc = torch.zeros_like(x)
    disc[iu[0][order], iu[1][order]] = law
    disc = disc + disc.T
    out = disc if power == 1.0 else torch.minimum(torch.maximum(disc, torch.minimum(x, raised)), torch.maximum(x, raised))
    if exponent != 1.0:
        out = out ** exponent
    return (1.0 - blend) * raised + blend * out
