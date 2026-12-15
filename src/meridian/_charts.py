"""All-row, fine-resolution graph optimization in overlapping map charts.

A chart's soft k-neighbor disc is q(t)=1/(1+t²), with t the squared
separation divided by the squared disc radius. Match its reference mass
to k. Keep this normalizer fixed during optimization: it measures the
resolution of the data *before* a chart can inflate or collapse.
"""
from __future__ import annotations

import numpy as np
import torch

from ._cuda import squared_topk


_WIDTH = 1024


def _interleave(x):
    x = (x | (x << 16)) & 0x0000FFFF0000FFFF
    x = (x | (x << 8)) & 0x00FF00FF00FF00FF
    x = (x | (x << 4)) & 0x0F0F0F0F0F0F0F0F
    x = (x | (x << 2)) & 0x3333333333333333
    return (x | (x << 1)) & 0x5555555555555555


def _interleave_3d(x):
    x = x & 0x1FFFFF
    x = (x | (x << 32)) & 0x1F00000000FFFF
    x = (x | (x << 16)) & 0x1F0000FF0000FF
    x = (x | (x << 8)) & 0x100F00F00F00F00F
    x = (x | (x << 4)) & 0x10C30C30C30C30C3
    return (x | (x << 2)) & 0x1249249249249249


def _morton(y):
    """Locality-preserving Morton Z-order keys in 2D or 3D (or leading 3 axes for d>3)."""
    dim = y.shape[1]
    if dim == 2:
        low = y.amin(0)
        unit = ((1 << 24) - 1) / (y.amax(0) - low).amax().clamp_min(1e-12)
        keys = torch.empty(len(y), device=y.device, dtype=torch.long)
        for first in range(0, len(y), 1 << 20):
            sl = slice(first, first + (1 << 20))
            xy = ((y[sl] - low) * unit).long()
            keys[sl] = _interleave(xy[:, 0]) | (_interleave(xy[:, 1]) << 1)
        return keys
    y3 = y[:, :3]
    low = y3.amin(0)
    unit = ((1 << 21) - 1) / (y3.amax(0) - low).amax().clamp_min(1e-12)
    keys = torch.empty(len(y), device=y.device, dtype=torch.long)
    for first in range(0, len(y), 1 << 20):
        sl = slice(first, first + (1 << 20))
        xyz = ((y3[sl] - low) * unit).long().clamp_(0, (1 << 21) - 1)
        keys[sl] = _interleave_3d(xyz[:, 0]) | (_interleave_3d(xyz[:, 1]) << 1) | (_interleave_3d(xyz[:, 2]) << 2)
    return keys


def _graph(x, k):
    """Exact k-NN within each chart. No across-batch distance matrix."""
    x = x - x.mean(1, keepdim=True)
    norms = x.square().sum(-1)
    dots = torch.bmm(x, x.transpose(1, 2))
    d, idx = squared_topk(dots, norms, norms, k, diagonal=True)
    d = d.clamp_min_(0).sqrt_()
    d = d - d[:, :, :1]
    weights = torch.softmax(-d / d.mean(2, keepdim=True).clamp_min(1e-9), 2)
    return idx, weights


def _squared_distance(u, v):
    return (u[:, :, None, :] - v[:, None, :, :]).square().sum(-1)


def _field(weights, q, sources):
    return q * weights.sum(2, keepdim=True) - torch.bmm(weights, sources)


def _optimize(y, idx, weights, steps):
    """Portable reference of the fused accelerator in _charts_cuda (2D, 3D, and d>3)."""
    groups, size, k = idx.shape
    out_dim = y.shape[-1]
    vol_exp = 2.0 / float(out_dim)
    d2 = _squared_distance(y, y)
    h2 = y.square().sum(2).mean(1)[:, None, None] * ((k / size) ** vol_exp)
    # Ball volume scales as radius^d; two fixed-point updates match neighbor mass to k.
    for t in range(3):
        q = (1 + (d2 / h2.clamp_min(1e-12)).square()).reciprocal_()
        q.diagonal(dim1=1, dim2=2).zero_()
        count = q.sum(2).mean(1)[:, None, None].clamp_min(1e-6)
        if t < 2:
            h2 = h2 * ((k / count) ** vol_exp)
    h = h2.clamp_min(1e-12).sqrt()
    # Compare the graph's support to a random permutation of this same
    # chart. If no excess support exists, don't manufacture local islands.
    edge_mass = q.gather(2, idx).mean((1, 2))[:, None, None]
    excess = (edge_mass * (size - 1) / count - 1).clamp_min_(0)
    tether = (k / size) / (excess.square() + k / size)
    del d2, q

    z0 = y / h
    z = z0
    ids = idx + torch.arange(groups, device=y.device)[:, None, None] * size
    m = v = 0.0
    for t in range(steps):
        delta = z[:, :, None] - z.reshape(-1, out_dim)[ids]
        r = delta.square().sum(-1)
        edge = (weights * r / (1 + r.square()))[..., None] * delta
        graph = edge.sum(2)
        graph.view(-1, out_dim).index_add_(0, ids.flatten(), -edge.view(-1, out_dim))
        # Gradient of the fixed-normalization rank objective plus an energy
        # distance to the original point cloud with kernel -log(1+r). The
        # latter resists false holes without fixing points to their old sites.
        r, s = _squared_distance(z, z), _squared_distance(z, z0)
        mass = r / (1 + r.square()).square() + 0.25 / (1 + r)
        pressure = _field(mass, z, z) - _field(0.25 / (1 + s), z, z0)
        force = 0.5 * graph - pressure / count + tether * (z - z0)
        m = 0.8 * m + 0.2 * force
        v = 0.95 * v + 0.05 * force.square().sum(-1, keepdim=True)
        z = z - 0.5 * (1 - (t / steps)**2) * m / (v.sqrt() + 1e-6)
    return z * h


def _solve(x, y, k, steps):
    idx, weights = _graph(x, k)
    center = y.mean(1, keepdim=True)
    z = (y - center).contiguous()
    if y.is_cuda and torch.version.cuda and z.size(1) == _WIDTH:
        if z.size(2) == 2:
            from ._charts_cuda import optimize_cuda
            if optimize_cuda(z, idx, weights, steps):
                return z + center
        elif z.size(2) == 3:
            from ._charts_cuda import optimize_cuda_3d
            if optimize_cuda_3d(z, idx, weights, steps):
                return z + center
    return _optimize(z, idx, weights, steps) + center


def refine(x, y, k, steps, device, mean, scale, metric="euclidean"):
    """Solve overlapping charts at four angles, reading each feature block once.

    The fitted map is stored on the host; besides sorting its coordinates,
    device memory only scales with one bounded group of charts, not n*d.
    """
    size = min(_WIDTH, len(x))
    k = min(k, size - 1)
    n = len(x)
    # Build only the order on the device. Keep the coordinates and feature
    # matrix on the host; index_select and index_copy_ parallelize the scatter
    # and gather, which otherwise dominate the CUDA solve.
    host_y = torch.from_numpy(y)
    keys = _morton(host_y.to(device))
    order = keys.argsort(stable=True).cpu()
    del keys
    out = torch.empty_like(host_y)
    host_x = torch.from_numpy(x) if min(x.strides) >= 0 and x.flags.writeable else None
    shift = torch.as_tensor(mean, device=device, dtype=torch.float64) if mean is not None else None
    # A Morton partition is axis-aligned. Bisect its angular gaps twice:
    # 0° (the full-map sort), 45°, 22.5°, -22.5°. The latter two complete
    # an even covering modulo 90° without another device transfer of X.
    out_dim = host_y.shape[1]
    if out_dim == 2:
        c, s = np.cos(np.pi / 8), np.sin(np.pi / 8)
        rotations = torch.tensor([[[1., 1.], [-1., 1.]],
                                  [[c, s], [-s, c]],
                                  [[c, -s], [s, c]]], device=device, dtype=host_y.dtype)
    else:
        a = np.cos(np.pi / 4)
        rz = np.array([[a, -a, 0.0], [a, a, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        rx = np.array([[1.0, 0.0, 0.0], [0.0, a, -a], [0.0, a, a]], dtype=np.float32)
        ry = np.array([[a, 0.0, a], [0.0, 1.0, 0.0], [-a, 0.0, a]], dtype=np.float32)
        if out_dim == 3:
            rotations = torch.as_tensor(np.stack([rz, rx, ry], axis=0), device=device, dtype=host_y.dtype)
        else:
            mats = []
            for r3 in (rz, rx, ry):
                m_rot = np.eye(out_dim, dtype=np.float32)
                m_rot[:3, :3] = r3
                mats.append(m_rot)
            rotations = torch.as_tensor(np.stack(mats, axis=0), device=device, dtype=host_y.dtype)
    # A partial last chart borrows context from its left neighbor, but
    # updates only its own rows. No padding or duplicate points in a chart.
    limit = (128 if device.type == "cuda" else 4) * size
    full = n // size * size
    for start in range(0, full, limit):
        ids = order[start:min(start + limit, full)]
        feats = host_x.index_select(0, ids) if host_x is not None else torch.from_numpy(x[ids.numpy()])
        coords = host_y.index_select(0, ids)
        refined = _refine_group(feats, coords, shift, scale, k, steps, size, rotations, device, metric)
        out.index_copy_(0, ids, refined)
    if full < n:
        ids = order[-size:]
        feats = torch.from_numpy(x[ids.numpy()])
        tail = _refine_group(feats, host_y[ids], shift, scale, k, steps, size, rotations, device, metric)
        out[order[full:]] = tail[full-n:]
    return out.numpy()


def _refine_group(x, y, shift, scale, k, steps, size, rotations, device, metric="euclidean"):
    from ._metrics import normalize_chunk_torch

    out_dim = y.shape[1]
    u = normalize_chunk_torch(x.to(device), metric, shift, scale)
    v = y.to(device)
    v = _solve(u.view(-1, size, u.shape[1]), v.view(-1, size, out_dim), k, steps).reshape(-1, out_dim)
    for rotation in rotations:
        order = _morton(v @ rotation).argsort(stable=True)
        updated = _solve(u[order].view(-1, size, u.shape[1]), v[order].view(-1, size, out_dim), k, steps)
        v[order] = updated.view(-1, out_dim)
    return v.cpu()
