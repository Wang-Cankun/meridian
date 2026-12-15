"""Warmed, matched CPU fit timings and exact 2-D neighborhood purity.

Install umap-learn, then run e.g.:
    python benchmarks/cpu_timing.py --adam mammoth.npz immune_33k_pca50.npz mnist_70k_pca50.npz

With --adam, include the opt-in umap-learn 0.6 pipeline in addition to the
library default. Each comparator uses the same eight cores by default.

Each public .npz must have an X matrix and a one-dimensional y label array.
The measured operations run on CPU only; no graph or layout is reused across
fits. For isolated host timings also pin this process to the requested cores.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time


def run(paths, threads, repeats, adam=False):
    for key in ('NUMBA_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = str(threads)
    import numba
    import numpy as np
    from scipy.spatial import cKDTree
    import torch
    import umap
    from meridian import MERIDIAN

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    print(json.dumps(dict(threads=threads, torch=torch.__version__, umap=umap.__version__,
                          numba=numba.__version__)), flush=True)
    methods = {
        'MERIDIAN': lambda: MERIDIAN(device='cpu'),
        'UMAP': lambda: umap.UMAP(n_jobs=threads, random_state=None),
    }
    if adam:
        methods['UMAP Adam'] = lambda: umap.UMAP(
            n_jobs=threads, random_state=None, compatibility_layout=False)
    # Exercise both the compiled graph path and the full optimizer.
    warm = np.random.default_rng(0).normal(size=(10000, 20)).astype('f')
    for create in methods.values():
        create().fit_transform(warm)

    for path in paths:
        with np.load(path) as data:
            X, labels = data['X'], data['y']
        assert X.ndim == 2 and labels.shape == (len(X),) and len(X) >= 16
        rows = np.random.default_rng(42).choice(len(X), min(3000, len(X)), replace=False)
        times = {m: [] for m in methods}
        for r in range(repeats):
            for method in list(methods)[::(-1 if r % 2 else 1)]:
                model = methods[method]()
                start = time.perf_counter()
                Y = model.fit_transform(X)
                seconds = time.perf_counter() - start
                times[method].append(seconds)
                assert Y.shape == (len(X), 2) and np.isfinite(Y).all()
                _, neighbors = cKDTree(Y).query(Y, k=16, workers=threads)
                other = neighbors != np.arange(len(X))[:, None]
                same = labels[neighbors] == labels[:, None]
                hit = (same & other & (other.cumsum(1) <= 15)).sum(1) / 15
                print(json.dumps(dict(data=path.name, method=method, run=r, fit_s=seconds,
                                      purity_all=hit.mean(), purity_probe=hit[rows].mean())), flush=True)
        med = {m: float(np.median(t)) for m, t in times.items()}
        print(json.dumps(dict(data=path.name, median_s=med,
                              speedup={m: t / med['MERIDIAN'] for m, t in med.items()
                                       if m != 'MERIDIAN'})), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='+', type=Path)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--adam', action='store_true',
                        help='also time the opt-in umap-learn 0.6 Adam pipeline')
    args = parser.parse_args()
    run(args.paths, args.threads, args.repeats, args.adam)
