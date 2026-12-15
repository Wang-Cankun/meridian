"""Unrolling stress battery: coiled-sheet variants that must unroll, and controls that must not.

Usage: python unroll_battery.py [--seeds 0 1 2] [--cases name ...] [--device cuda]
Every case is synthetic and public (scikit-learn generators + numpy).
"""
from __future__ import annotations
import argparse, json, sys, time
import numpy as np
from scipy.stats import spearmanr
from sklearn.datasets import make_swiss_roll, make_s_curve


def roll(n=15000, noise=0.05, seed=0, height=1.0, hole=None, dim=3, density=None):
    X, t = make_swiss_roll(n_samples=n, noise=0.0, random_state=seed)
    h = X[:, 1].copy()
    rng = np.random.default_rng(seed + 1000)
    keep = np.ones(n, bool)
    if hole == "rect":      # rectangular hole in the middle of the sheet (sheet coordinates)
        keep = ~((t > 8.0) & (t < 11.5) & (h > 6.0) & (h < 15.0))
    elif hole == "round":
        keep = ((t - 10.0) / 2.2) ** 2 + ((h - 10.5) / 5.5) ** 2 > 1.0
    elif hole == "two":
        keep = (((t - 7.5) / 1.2) ** 2 + ((h - 6.0) / 3.5) ** 2 > 1.0) & (((t - 11.5) / 1.2) ** 2 + ((h - 15.0) / 3.5) ** 2 > 1.0)
    elif hole == "slit":    # a long cut across most of the height
        keep = ~((t > 9.6) & (t < 10.4) & (h > 4.0))
    if density == "gradient":   # ten times more points at one end of the sheet than the other
        keep &= rng.uniform(size=n) < 0.1 + 0.9 * (t - t.min()) / (t.max() - t.min())
    X[:, 1] *= height
    X = X + noise * rng.normal(size=X.shape)
    X, t, h = X[keep], t[keep], h[keep]
    if dim > 3:
        Q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
        X = np.concatenate([X, np.zeros((len(X), dim - 3))], 1) @ Q
        X = X + 0.05 * rng.normal(size=X.shape)
    return X.astype(np.float32), t, h * height


def roll_plus_blobs(n_roll=10000, n_blob=1500, n_blobs=4, seed=0, dim=3, two_rolls=False):
    X, t, h = roll(n_roll, 0.05, seed)
    rng = np.random.default_rng(seed + 7)
    # blobs far from the roll (roll spans about [-10, 13] x [0, 21] x [-11, 14])
    dirs = rng.normal(size=(n_blobs, 3)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    centers = np.array([1.0, 10.5, 1.0]) + 45.0 * dirs
    Xb = np.concatenate([c + 2.0 * rng.normal(size=(n_blob, 3)) for c in centers])
    lab = np.concatenate([np.zeros(len(X), int)] + [np.full(n_blob, i + 1) for i in range(n_blobs)])
    Xall = np.concatenate([X, Xb])
    if two_rolls:
        X2, t2, _ = roll(n_roll, 0.05, seed + 50)
        Xall = np.concatenate([Xall, X2[:, [2, 0, 1]] + np.array([70.0, 0.0, 0.0])])
        lab = np.concatenate([lab, np.full(len(X2), -1)])
        t = (t, t2)
    if dim > 3:
        Q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
        Xall = np.concatenate([Xall, np.zeros((len(Xall), dim - 3))], 1) @ Q + 0.05 * rng.normal(size=(len(Xall), dim))
    return Xall.astype(np.float32), t, lab


def _diag(m):
    d = getattr(m, "geodesic_diag_", {})
    out = {k: round(float(v), 4) for k, v in d.items() if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool)}
    comps = sorted(d.get("components", []), key=lambda c: -c.get("mass", 0))[:3]
    if comps:
        out["top"] = [{k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in c.items()} for c in comps]
    return out


def t_spearman(Y, t):
    Yc = Y - Y.mean(0, keepdims=True)
    return max(abs(float(spearmanr(Yc[:, 0] * np.cos(a) + Yc[:, 1] * np.sin(a), t).statistic))
               for a in np.linspace(0, np.pi, 180, endpoint=False))


def sheet_r2(Y, t, h):
    """R^2 of the best similarity-free linear map from the true flat sheet (arc length, height) to Y."""
    s = 0.5 * (t * np.sqrt(1 + t * t) + np.arcsinh(t))
    A = np.c_[s - s.mean(), h - h.mean()]
    Yc = Y - Y.mean(0)
    coef, *_ = np.linalg.lstsq(A, Yc, rcond=None)
    return 1.0 - ((Yc - A @ coef) ** 2).sum() / (Yc ** 2).sum()


def knn_purity(Y, lab, k=15):
    from sklearn.neighbors import NearestNeighbors
    idx = NearestNeighbors(n_neighbors=k + 1).fit(Y).kneighbors(Y, return_distance=False)[:, 1:]
    return float((lab[idx] == lab[:, None]).mean())


def controls(seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    v = rng.normal(size=(6000, 3)); out["sphere"] = v / np.linalg.norm(v, axis=1, keepdims=True)
    v = rng.normal(size=(6000, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
    out["ball"] = v * rng.uniform(size=(6000, 1)) ** (1 / 3)
    a, b = rng.uniform(0, 2 * np.pi, 8000), rng.uniform(0, 2 * np.pi, 8000)
    out["torus"] = np.c_[(3 + np.cos(b)) * np.cos(a), (3 + np.cos(b)) * np.sin(a), np.sin(b)]
    a, z = rng.uniform(0, 2 * np.pi, 8000), rng.uniform(0, 4, 8000)
    out["cylinder"] = np.c_[np.cos(a), np.sin(a), z]
    out["flat_disk"] = np.c_[rng.normal(size=(6000, 2)), np.zeros(6000)]
    out["gauss20d"] = rng.normal(size=(8000, 20))
    c = rng.normal(0, 5, size=(8, 20))
    out["clusters20d"] = np.concatenate([ci + 0.7 * rng.normal(size=(1000, 20)) for ci in c])
    c = rng.normal(0, 6, size=(5, 3))
    out["blobs3d"] = np.concatenate([ci + rng.normal(size=(1500, 3)) for ci in c])
    return {k: v.astype(np.float32) for k, v in out.items()}


CASES = {
    "standard":  dict(n=15000, noise=0.05),
    "height_x3": dict(n=15000, noise=0.05, height=3.0),
    "height_d4": dict(n=15000, noise=0.05, height=0.25),
    "holed":     dict(n=15000, noise=0.05, hole="rect"),
    "n3000":     dict(n=3000, noise=0.0),
    "noise0.5":  dict(n=15000, noise=0.5),
    "noise0.7":  dict(n=15000, noise=0.7),
    "noise1.0":  dict(n=15000, noise=1.0),
    "roll50d":   dict(n=15000, noise=0.05, dim=50),
}
EXTENDED = {
    "hole_round":   dict(n=15000, noise=0.05, hole="round"),
    "hole_two":     dict(n=15000, noise=0.05, hole="two"),
    "hole_slit":    dict(n=15000, noise=0.05, hole="slit"),
    "height_x5":    dict(n=15000, noise=0.05, height=5.0),
    "height_d8":    dict(n=15000, noise=0.05, height=0.125),
    "n3000_noisy":  dict(n=3000, noise=0.3),
    "n1500":        dict(n=1500, noise=0.0),
    "n60000":       dict(n=60000, noise=0.05),
    "noise0.85":    dict(n=15000, noise=0.85),
    "density_grad": dict(n=30000, noise=0.05, density="gradient"),
    "roll50d_noise0.7": dict(n=15000, noise=0.7, dim=50),
    "holed_x3_noise0.5": dict(n=15000, noise=0.5, hole="rect", height=3.0),
}
TARGET = {"standard": 0.999, "height_x3": 0.95, "height_d4": 0.95, "holed": 0.95, "n3000": 0.97,
          "noise0.5": 0.999, "noise0.7": 0.90, "noise1.0": 0.90, "roll50d": 0.999, "roll+blobs": 0.95, "s_curve": 0.999}


def more_controls(seed=0):
    rng = np.random.default_rng(seed + 99)
    out = {}
    v = rng.normal(size=(6000, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True); v[:, 2] = np.abs(v[:, 2])
    out["hemisphere"] = v
    u, w = rng.uniform(-1, 1, 8000), rng.uniform(-1, 1, 8000)
    out["saddle"] = np.c_[u, w, 1.5 * (u * u - w * w)]
    out["paraboloid"] = np.c_[u, w, 1.5 * (u * u + w * w)]
    a, r = rng.uniform(0, 4 * np.pi, 8000), rng.uniform(0.3, 1.5, 8000)
    out["helicoid"] = np.c_[r * np.cos(a), r * np.sin(a), 0.5 * a]
    out["gauss2d_in_10d"] = np.c_[rng.normal(size=(6000, 2)), 0.02 * rng.normal(size=(6000, 8))]
    out["gauss3d"] = rng.normal(size=(8000, 3))
    out["cube_surface"] = (lambda p: p / np.abs(p).max(1, keepdims=True))(rng.normal(size=(8000, 3)))
    c = rng.normal(0, 4, size=(6, 50))
    out["clusters50d"] = np.concatenate([ci + rng.normal(size=(1500, 50)) for ci in c])
    return {k: v.astype(np.float32) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--cases", nargs="+", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-controls", action="store_true")
    ap.add_argument("--extended", action="store_true")
    ap.add_argument("--save", default=None)
    args = ap.parse_args()
    from meridian import MERIDIAN
    rows = []
    cases = dict(CASES)
    names = list(CASES) + ["roll+blobs", "s_curve"]
    if args.extended:
        cases.update(EXTENDED)
        names += list(EXTENDED) + ["roll+blobs50d", "two_rolls+blobs", "sk_hole"]
    for name in names:
        if args.cases and name not in args.cases:
            continue
        for seed in args.seeds:
            lab = None
            if name.startswith("roll+blobs") or name == "two_rolls+blobs":
                X, t, lab = roll_plus_blobs(seed=seed, dim=50 if name.endswith("50d") else 3, two_rolls=name.startswith("two"))
            elif name == "s_curve":
                X, t = make_s_curve(15000, noise=0.05, random_state=seed); X = X.astype(np.float32); h = X[:, 1]
            elif name == "sk_hole":
                X, t = make_swiss_roll(15000, noise=0.05, random_state=seed, hole=True); X = X.astype(np.float32); h = X[:, 1]
            else:
                X, t, h = roll(seed=seed, **cases[name])
            t0 = time.time()
            m = MERIDIAN(seed=42, device=args.device).fit(X)
            dt = time.time() - t0
            Y = m.embedding_
            row = dict(case=name, seed=seed, n=len(X), fit_s=round(dt, 2), alpha=round(float(m.alpha_geo_), 4))
            if lab is None:
                row["t_sp"] = round(t_spearman(Y, t), 4)
                if name != "s_curve":
                    row["sheet_r2"] = round(float(sheet_r2(Y, t, h)), 4)
            else:
                r = lab == 0
                t1 = t[0] if isinstance(t, tuple) else t
                row["t_sp"] = round(t_spearman(Y[r], t1), 4)
                if isinstance(t, tuple):
                    row["t_sp2"] = round(t_spearman(Y[lab == -1], t[1]), 4)
                    row["t_sp"] = min(row["t_sp"], row["t_sp2"])
                row["purity"] = round(knn_purity(Y, lab), 4)
                # blob compactness: blob RMS radius relative to the roll's RMS radius
                rr = np.sqrt(((Y[r] - Y[r].mean(0)) ** 2).sum(1).mean())
                row["blob_rel_radius"] = round(float(np.mean([np.sqrt(((Y[lab == i] - Y[lab == i].mean(0)) ** 2).sum(1).mean()) for i in range(1, lab.max() + 1)]) / rr), 3)
            row["pass"] = bool(row["t_sp"] >= TARGET.get(name, 0.95))
            row["diag"] = _diag(m)
            rows.append(row); print(json.dumps(row), flush=True)
            if args.save:
                np.save(f"{args.save}_{name}_s{seed}.npy", Y)
    if not args.no_controls and not args.cases:
        ctl = controls(0)
        if args.extended:
            ctl.update({k + "_s1": v for k, v in controls(1).items()}); ctl.update(more_controls(0))
        for name, X in ctl.items():
            m = MERIDIAN(seed=42, device=args.device).fit(X)
            row = dict(case="ctl:" + name, n=len(X), alpha=m.alpha_geo_, **{"pass": bool(m.alpha_geo_ == 0.0)}, diag=_diag(m))
            rows.append(row); print(json.dumps(row), flush=True)
    print("PASS %d / %d" % (sum(r["pass"] for r in rows), len(rows)))


if __name__ == "__main__":
    main()
