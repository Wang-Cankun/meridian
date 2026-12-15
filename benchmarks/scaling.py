"""Public stress tests for the streaming layout (one CUDA GPU).

Example: PYTHONPATH=src python benchmarks/scaling.py --out results --name v3
Install scikit-learn to run the optional held-out cover-type test. This is a
benchmark, not part of MERIDIAN. No synthetic labels enter fit or transform.
The exact 15-neighbor probes search the ENTIRE dataset in both spaces. The
clock and allocator peaks cover fit_transform (including copying the result
back to host), not data generation, plotting or exact benchmark evaluation.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import spearmanr
import torch

from meridian import MERIDIAN
import meridian


def branching(n, d=48, seed=2026, dtype='float32'):
    """Six overlapping trunks with two curved branches each and noisy endpoints.

    Frequencies decrease geometrically by a factor of 100 from the most to
    the least common branch. Roughly three fifths of each branch concentrate
    near an endpoint; the others fill a trajectory with varying thickness.
    """
    rng = np.random.default_rng(seed)
    families = 6
    branches = 2 * families
    p = np.geomspace(1, .01, branches)
    p /= p.sum()
    trunks = rng.normal(size=(families, d)).astype('f')
    tips = rng.normal(size=(branches, d)).astype('f')
    bends = rng.normal(size=(branches, d)).astype('f')
    a = rng.normal(size=(6, d)).astype('f') / np.sqrt(np.float32(6))
    b = rng.normal(size=(6, d)).astype('f') / np.sqrt(np.float32(6))
    x = np.empty((n, d), dtype=dtype)
    labels = np.empty(n, dtype=np.int32)
    for start in range(0, n, 131072):
        sl = slice(start, min(n, start + 131072))
        m = sl.stop - start
        ids = rng.choice(branches, m, p=p)
        labels[sl] = ids
        t = rng.random((m, 1), dtype=np.float32)
        at_tip = rng.random((m, 1)) < .62
        tip = .83 + .11 * rng.standard_normal((m, 1), dtype='f')
        t = np.where(at_tip, tip, t).astype('f')
        v = np.maximum(t - .35, 0) / .65
        u = np.minimum(t / .5, 1)
        center = (1.1 * u * trunks[ids // 2] + 1.65 * v * v * tips[ids]
                  + .45 * np.sin(np.pi * v) * bends[ids])
        z = rng.standard_normal((m, 6), dtype='f')
        width = .18 + .35 * (1 - np.exp(-18 * (t - .85)**2))
        x[sl] = (center + width * (z @ a + .45 * np.sin(z @ b))
                 + .27 * rng.standard_normal((m, d), dtype='f'))
    return x, labels


def canvas_occupancy(y, size=512):
    """Fraction of occupied bins in a square spanning the central 99%.

    Both axes use the larger interquantile span, starting at their own
    0.5th percentiles. Each point in the square contributes to one bin.
    """
    low, high = np.quantile(y, [.005, .995], axis=0)
    scale = size / max(float((high - low).max()), 1.e-12)
    occupied = np.zeros((size, size), dtype=bool)
    for start in range(0, len(y), 262144):
        xy = np.floor((y[start:start+262144] - low) * scale)
        ix, iy = xy[((xy >= 0) & (xy < size)).all(1)].astype(np.intp).T
        occupied[ix, iy] = True
    return float(occupied.mean())


def synthetic(kind: str, n: int, d: int = 48, seed: int = 2026, dtype='float32'):
    """Generate multiscale populations and a no-structure control.

    'branch': curved transitions with noisy, imbalanced endpoints.
    'sheet': one connected nonlinear 6D manifold plus independent noise.
    'nested': eight imbalanced families of 64 noisy, anisotropic subpopulations.
    'normal': one isotropic, high-dimensional cloud (negative control for tears).
    """
    if kind == 'branch':
        return branching(n, d, seed, dtype)
    rng = np.random.default_rng(seed)
    X = np.empty((n, d), dtype=dtype)
    labels = np.zeros(n, dtype=np.int32)
    families = 8
    per_family = 64
    p = 1 / np.sqrt(np.arange(1, 1 + families)); p /= p.sum()
    centers = 3 * rng.standard_normal((families, d), dtype='f')
    fine = rng.standard_normal((families * per_family, d), dtype='f')
    A = rng.standard_normal((6, d), dtype='f') / np.float32(np.sqrt(6))
    B = rng.standard_normal((6, d), dtype='f') / np.float32(np.sqrt(6))
    for start in range(0, n, 131072):
        sl = slice(start, min(start + 131072, n)); m = sl.stop - start
        noise = rng.standard_normal((m, d), dtype='f')
        if kind == 'normal':
            X[sl] = noise
        else:
            u = rng.standard_normal((m, 6), dtype='f')
            local = u @ A + 0.5 * np.sin(u @ B)
            if kind == 'sheet':
                X[sl] = local + 0.04 * noise
            elif kind == 'nested':
                fam = rng.choice(families, m, p=p)
                leaf = fam * per_family + rng.integers(per_family, size=m)
                labels[sl] = leaf
                X[sl] = centers[fam] + fine[leaf] + 0.35 * local + 0.1 * noise
            else:
                raise ValueError(kind)
    return X, labels


def cover_type():
    from sklearn.datasets import fetch_covtype
    from sklearn.preprocessing import StandardScaler
    data = fetch_covtype()
    X = StandardScaler().fit_transform(data.data[:, :10]).astype('f')
    return X, data.target.astype(np.int32)


def exact_neighbors(X, rows, k=15, device='cuda', reference_block=262144, query_block=512):
    """Blocked full-reference Euclidean kNN; mask self by original row ID.

    Double precision matters particularly in a dense 2-D map: subtracting
    nearly equal float32 dot products can turn distinct neighbors into ties.
    The top k of a union can only include points in the top k of each block.
    """
    q = torch.as_tensor(X[rows], device=device, dtype=torch.float64)
    q2 = q.square().sum(1)
    best = torch.full((len(q), k), torch.inf, dtype=q.dtype, device=device)
    ids = torch.full_like(best, -1, dtype=torch.long)
    rows = torch.as_tensor(rows, device=device)
    for j in range(0, len(X), reference_block):
        block = torch.as_tensor(X[j:j + reference_block], dtype=q.dtype, device=device)
        b2 = block.square().sum(1)
        for i in range(0, len(q), query_block):
            sl = slice(i, i + query_block)
            dist = q[sl] @ block.T
            dist.mul_(-2).add_(b2).add_(q2[sl, None])
            local = rows[sl] - j
            inside = (local >= 0) & (local < len(block))
            dist[inside, local[inside]] = torch.inf
            vals, indices = torch.topk(dist, min(k, len(block)), dim=1, largest=False)
            del dist
            vals, columns = torch.topk(torch.cat((best[sl], vals), dim=1), k, dim=1, largest=False)
            ids[sl] = torch.gather(torch.cat((ids[sl], indices + j), dim=1), 1, columns)
            best[sl] = vals
    if not torch.isfinite(best).all() or (ids < 0).any():
        raise RuntimeError("Failed to find k distinct finite neighbors")
    return ids.cpu().numpy()


def evaluate(X, Y, labels, kind, probes=3000, cache=None):
    rng = np.random.default_rng(42)
    rows = np.sort(rng.choice(len(X), min(probes, len(X)), replace=False))
    if cache is not None and cache.exists():
        nx = np.load(cache)
    else:
        nx = exact_neighbors(X, rows)
        if cache is not None:
            np.save(cache, nx)
    ny = exact_neighbors(Y, rows)
    if (ny == rows[:, None]).any() or (nx == rows[:, None]).any():
        raise RuntimeError("Self neighbor in exact neighbor check")
    hit = (nx[:, :, None] == ny[:, None, :]).any(2).mean(1)
    metrics = {'knn15_recall': float(hit.mean()), 'recall_se': float(hit.std()/np.sqrt(len(hit)))}
    if kind in ('nested', 'covtype'):
        metrics['knn15_purity'] = float((labels[rows, None] == labels[ny]).mean())
        parent = labels // 64 if kind == 'nested' else labels
        sel = parent[rows] == np.bincount(parent).argmax()
        metrics['largest_family_recall'] = float(hit[sel].mean())
        metrics['largest_family_n'] = int(sel.sum())
    i, j = rng.integers(0, len(Y), size=(2, 50000))
    neq = i != j; i, j = i[neq], j[neq]
    dx = np.linalg.norm(X[i].astype('d') - X[j], axis=1)
    dy = np.linalg.norm(Y[i] - Y[j], axis=1)
    metrics['global_spearman'] = float(spearmanr(dx, dy).statistic)
    metrics['span'] = float(np.ptp(Y, axis=0).max())
    metrics['canvas_occupancy'] = canvas_occupancy(Y)
    return metrics


def repeat_error(model, X, Y, n):
    if n == 0 or n >= len(X):
        n = len(X); rows = None
    else:
        rows = np.random.default_rng(113).choice(len(X), size=n, replace=False)
    errors = np.empty(n, dtype='f')
    span = float(np.ptp(Y, axis=0).max())
    before = hashlib.sha256(model.embedding_).digest()
    torch.cuda.synchronize(); start = time.perf_counter()
    for i in range(0, n, 65536):
        sl = slice(i, min(i+65536, n)); sel = sl if rows is None else rows[sl]
        errors[sl] = np.linalg.norm(Y[sel] - model.transform(X[sel]), axis=1) / max(span, 1e-12)
    torch.cuda.synchronize(); elapsed = time.perf_counter() - start
    assert before == hashlib.sha256(model.embedding_).digest()
    if not np.isfinite(errors).all():
        raise RuntimeError("Non-finite re-projection")
    return {'reprojected': n, 'transform_s': elapsed, 'frac_gt_5pct': float((errors > .05).mean()),
            'rel_error_q50_q95_q99_max': np.quantile(errors, [.5, .95, .99, 1]).tolist()}


def run(args):
    torch.set_num_threads(8)
    args.out.mkdir(parents=True, exist_ok=True)
    src = Path(meridian.__file__).parent
    config = hashlib.sha256(b''.join(f.read_bytes() for f in sorted(src.glob('*.py')))).hexdigest()
    # Warm device, BLAS and FFT once on unrelated random data.
    MERIDIAN(device='cuda', n_epochs=4).fit(np.random.default_rng(0).standard_normal((3000, 12), dtype='f'))
    for kind in args.kind:
        X, labels = cover_type() if kind == 'covtype' else synthetic(kind, args.n, args.d, args.seed, args.dtype)
        key = f'{kind}_{len(X)}x{X.shape[1]}_{X.dtype}_{args.seed}'
        ident = f'{args.name}_{key}'
        dest = args.out / (ident+'.npy')
        print('INPUT', ident, config[:10], flush=True)
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        model = MERIDIAN(device='cuda')
        Y = model.fit_transform(X)
        torch.cuda.synchronize()
        stats = dict(fit_s=time.perf_counter()-started, allocated_GB=torch.cuda.max_memory_allocated()/1e9,
                     reserved_GB=torch.cuda.max_memory_reserved()/1e9)
        print('FIT', stats, flush=True)
        assert Y.shape == (len(X), 2) and np.isfinite(Y).all()
        if args.save:
            np.save(dest, Y)
        if args.reproject >= 0:
            stats.update(repeat_error(model, X, Y, args.reproject))
        if args.probes:
            fingerprint = hashlib.sha256(memoryview(X).cast('B')).hexdigest()[:16]
            cache = args.out / f'exact_{key}_{args.probes}_{fingerprint}.npy'
            stats.update(evaluate(X, Y, labels, kind, args.probes, cache=cache))
        record = dict(run_id=ident, parent_run_id=args.parent, config_sha=config, seed=args.seed, status='ok',
                      metrics=stats, snapshot_path=str(dest) if args.save else None, render_path=None)
        with open(args.out/'ledger.jsonl','a') as f:
            print(json.dumps(record),file=f)
        print('EVAL',json.dumps(record),flush=True)
        del X, Y, labels, model


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--parent')
    ap.add_argument('--kind',nargs='+',default=['sheet','nested','normal'],choices=['sheet','nested','normal','branch','covtype'])
    ap.add_argument('--n', type=int, default=2_000_000)
    ap.add_argument('--d', type=int, default=48)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--dtype',choices=['float32','float16'],default='float32')
    ap.add_argument('--probes',type=int,default=3000)
    ap.add_argument('--reproject',type=int,default=0, help='0 = all, negative = skip')
    ap.add_argument('--save', action='store_true')
    run(ap.parse_args())
