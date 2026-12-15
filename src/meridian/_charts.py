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
    import math
    groups, size, k = idx.shape
    out_dim = y.shape[-1]
    d2 = _squared_distance(y, y)
    # Dimension-free log-Newton calibration of chart bandwidth h so mean neighbor mass == k.
    log_h2 = torch.log(
        (y.square().sum(2).mean(1) * ((k / size) ** (2.0 / float(out_dim)))).clamp_min(1e-12)
    )[:, None, None]
    log_k = math.log(float(k))
    for t in range(6):
        inv_h2 = torch.exp(-log_h2)
        q = (1.0 + (d2 * inv_h2).square()).reciprocal_()
        q.diagonal(dim1=1, dim2=2).zero_()
        count = q.sum(2).mean(1)[:, None, None].clamp_min(1e-6)
        err_h = log_k - torch.log(count)
        if bool((err_h.abs() < 0.02).all()):
            break
        if t < 5:
            deriv = (2.0 * (q * (1.0 - q)).sum(2).mean(1)[:, None, None] / count).clamp_min(0.15)
            step_h = torch.where(err_h.abs() < 0.02, torch.zeros_like(err_h), torch.clamp(err_h / deriv, -2.5, 2.5))
            log_h2 = log_h2 + step_h
    h = torch.exp(0.5 * log_h2).clamp_min(1e-6)
    # Per-point excess support relative to a random permutation of this chart:
    # well-supported points refine freely while Morton seam points stay anchored.
    edge_mass = q.gather(2, idx).mean(2, keepdim=True)
    excess = (edge_mass * (size - 1) / count - 1.0).clamp_min_(0.0)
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
        elif 4 <= z.size(2) <= 32:
            from ._charts_cuda import optimize_cuda_nd
            if optimize_cuda_nd(z, idx, weights, steps):
                return z + center
    if not y.is_cuda and z.size(2) in (2, 3) and z.dtype == torch.float32:
        from ._cpu import optimize_cpu_charts
        return optimize_cpu_charts(z, idx, weights, steps) + center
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
            # Deterministic Haar orthogonal views across all d axes so every coordinate
            # participates evenly in the 3D Morton Z-order partitions.
            rng_q = np.random.default_rng(out_dim)
            mats = [np.linalg.qr(rng_q.normal(size=(out_dim, out_dim)))[0].astype(np.float32) for _ in range(3)]
            rotations = torch.as_tensor(np.stack(mats, axis=0), device=device, dtype=host_y.dtype)
    # A partial last chart borrows context from its left neighbor, but
    # updates only its own rows. No padding or duplicate points in a chart.
    limit = ((128 if out_dim <= 3 else (64 if out_dim <= 32 else 16)) if device.type == "cuda" else 4) * size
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


@torch.no_grad()
def refine_on_device(u: torch.Tensor, v: torch.Tensor, k: int, steps: int, *, chart_width: int | None = None) -> torch.Tensor:
    """Zero-copy on-device overlapping Morton local chart refinement for already-normalized X_t and Y_t."""
    n = len(u)
    width = _WIDTH if chart_width is None else int(chart_width)
    size = min(width, n)
    k = min(k, size - 1)
    if size < 4 or steps <= 0:
        return v
    dev = v.device
    out_dim = v.shape[1]
    if out_dim == 2:
        c, s = np.cos(np.pi / 8), np.sin(np.pi / 8)
        rotations = torch.tensor(
            [[[1.0, 1.0], [-1.0, 1.0]], [[c, s], [-s, c]], [[c, -s], [s, c]]],
            device=dev, dtype=v.dtype,
        )
    elif out_dim == 3:
        a = np.cos(np.pi / 4)
        rz = np.array([[a, -a, 0.0], [a, a, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        rx = np.array([[1.0, 0.0, 0.0], [0.0, a, -a], [0.0, a, a]], dtype=np.float32)
        ry = np.array([[a, 0.0, a], [0.0, 1.0, 0.0], [-a, 0.0, a]], dtype=np.float32)
        rotations = torch.as_tensor(np.stack([rz, rx, ry], axis=0), device=dev, dtype=v.dtype)
    else:
        rng_q = np.random.default_rng(out_dim)
        mats = [np.linalg.qr(rng_q.normal(size=(out_dim, out_dim)))[0].astype(np.float32) for _ in range(3)]
        rotations = torch.as_tensor(np.stack(mats, axis=0), device=dev, dtype=v.dtype)

    has_cuda_kernel = False
    if dev.type == "cuda" and out_dim <= 32:
        try:
            from cuda.bindings import driver as _drv  # noqa: F401
            has_cuda_kernel = True
        except ImportError:
            has_cuda_kernel = False
    if dev.type == "cuda":
        if has_cuda_kernel:
            max_groups = 128 if out_dim <= 3 else 32
        else:
            # Portable PyTorch fallback materializes (G, size, size, out_dim): bound VRAM < 1.5 GB
            max_groups = max(1, min(16, int(24 // max(1, out_dim))))
    else:
        max_groups = 16
    limit = max_groups * size

    full = (n // size) * size
    out = v.clone()
    # Pass 0 + 3 rotated Morton passes directly on device (zero PCIe copy, chunked for bounded VRAM!)
    for rot in (None, rotations[0], rotations[1], rotations[2]):
        keys = _morton(out if rot is None else (out @ rot))
        order = keys.argsort(stable=True)
        for start in range(0, full, limit):
            ids = order[start:min(start + limit, full)]
            upd = _solve(u[ids].view(-1, size, u.shape[1]), out[ids].view(-1, size, out_dim), k, steps)
            out[ids] = upd.view(-1, out_dim)
        if full < n:
            ids = order[-size:]
            tail = _solve(u[ids].view(1, size, u.shape[1]), out[ids].view(1, size, out_dim), k, steps).view(size, out_dim)
            out[order[full:]] = tail[full - n:]
    return out - out.mean(dim=0, keepdim=True)
