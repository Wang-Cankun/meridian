"""Novelty and open-space placement on held-out classes.

For each split two classes are removed from the data, a model is fitted on 80% of the
remaining rows, and the other 20% (in-distribution) plus the removed classes (unseen) are
passed to transform_with_diagnostics. Reports, per split and averaged:

  auroc_novelty   AUROC of the model's novelty score, unseen vs in-distribution
  auroc_knn15     the same for the plain mean distance to the 15 nearest fitted rows
  inside_id/ood   share of queries placed inside the fitted map (their 15th nearest fitted
                  point is closer than twice the map's median 16th-neighbour distance)
  clear_id/ood    share of queries placed in open space (no fitted point within that distance)
  ood_together    share of an unseen query's 15 nearest map points (fitted + all queries)
                  that are unseen queries too
  id_purity       label purity of the 15 nearest fitted points of in-distribution queries
  id_recall       15-NN recall of in-distribution queries against the fitted rows

Usage: python novelty_splits.py data.npz [--pairs 7] [--seed 7] [--device auto]
The .npz holds X (n, d) and integer labels y. The first split holds out the classes at the
1/3 and 2/3 rank by size; the others are random pairs drawn from --seed.
"""
from __future__ import annotations
import argparse, json
import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def splits(y, n_pairs=7, seed=7):
    uniq = np.unique(y)
    counts = sorted([(c, int((y == c).sum())) for c in uniq], key=lambda t: t[1])
    default_pair = [counts[len(counts) // 3][0], counts[2 * len(counts) // 3][0]] if len(counts) >= 6 else [counts[0][0]]
    rng = np.random.default_rng(seed)
    pairs = [(default_pair, 123)] + [(sorted(rng.choice(uniq, 2, replace=False).tolist()), 200 + j) for j in range(n_pairs)]
    seen = set()
    for ood, sd in pairs:
        if tuple(ood) in seen:
            continue
        seen.add(tuple(ood))
        r = np.random.default_rng(sd)
        is_ood = np.isin(y, ood)
        perm = r.permutation(np.nonzero(~is_ood)[0])
        n = int(0.8 * len(perm))
        yield [int(c) for c in ood], perm[:n], perm[n:], np.nonzero(is_ood)[0]


def _knn(Q, R, k, dev, exclude_first=False):
    Q = torch.as_tensor(np.asarray(Q, dtype=np.float32), device=dev)
    R = torch.as_tensor(np.asarray(R, dtype=np.float32), device=dev)
    idx, dist = [], []
    for i in range(0, len(Q), 2048):
        d, ix = torch.cdist(Q[i:i + 2048], R).topk(k + int(exclude_first), largest=False)
        idx.append(ix[:, int(exclude_first):].cpu()); dist.append(d[:, int(exclude_first):].cpu())
    return torch.cat(idx).numpy(), torch.cat(dist).numpy()


def run_split(model_cls, X, y, ood, tr, te, oo, device, k=15):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = model_cls(seed=42, device=device)
    Ytr = m.fit_transform(X[tr])
    ri = m.transform_with_diagnostics(X[te])
    ro = m.transform_with_diagnostics(X[oo])
    lab = np.r_[np.zeros(len(te)), np.ones(len(oo))]
    row = {"ood": ood, "n": [len(tr), len(te), len(oo)]}
    row["auroc_novelty"] = float(roc_auc_score(lab, np.r_[ri["novelty"], ro["novelty"]]))
    hi_te, hd_te = _knn(X[te], X[tr], k, dev)
    _, hd_oo = _knn(X[oo], X[tr], k, dev)
    row["auroc_knn15"] = float(roc_auc_score(lab, np.r_[hd_te.mean(1), hd_oo.mean(1)]))
    _, d_ref = _knn(Ytr[:: max(1, len(Ytr) // 3000)], Ytr, 16, dev)
    rk = float(np.median(d_ref[:, -1]))
    li_te, ld_te = _knn(ri["Y"], Ytr, k, dev)
    _, ld_oo = _knn(ro["Y"], Ytr, k, dev)
    row["inside_id"] = float((ld_te[:, -1] < 2 * rk).mean())
    row["inside_ood"] = float((ld_oo[:, -1] < 2 * rk).mean())
    row["clear_id"] = float((ld_te[:, 0] > 2 * rk).mean())
    row["clear_ood"] = float((ld_oo[:, 0] > 2 * rk).mean())
    allY = np.concatenate([Ytr, ri["Y"], ro["Y"]])
    is_oo = np.r_[np.zeros(len(Ytr) + len(te), bool), np.ones(len(oo), bool)]
    ni, _ = _knn(ro["Y"], allY, k, dev, exclude_first=True)
    row["ood_together"] = float(is_oo[ni].mean())
    row["ood_share"] = float(is_oo.mean())
    row["id_purity"] = float((y[tr][li_te] == y[te][:, None]).mean())
    row["id_recall"] = float(np.mean([len(np.intersect1d(a, b)) / k for a, b in zip(hi_te[:2000], li_te[:2000])]))
    row["id_support_lt_half"] = float((ri["in_dist_support"] < 0.5).mean())
    row["ood_support_lt_half"] = float((ro["in_dist_support"] < 0.5).mean())
    return row, dict(Ytr=Ytr, Yte=ri["Y"], Yoo=ro["Y"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--pairs", type=int, default=7)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save", default=None, help="prefix for saved layouts of the first split")
    args = ap.parse_args()
    from meridian import MERIDIAN
    d = np.load(args.data, allow_pickle=True)
    X = d["X"].astype(np.float32)
    y = d["y"]
    if y.dtype.kind not in "iu":
        y = np.unique(y, return_inverse=True)[1]
    rows = []
    for j, (ood, tr, te, oo) in enumerate(splits(y, args.pairs, args.seed)):
        row, lay = run_split(MERIDIAN, X, y, ood, tr, te, oo, args.device)
        rows.append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        if args.save and j == 0:
            np.savez(args.save + ".npz", ytr=y[tr], yte=y[te], yoo=y[oo], **lay)
    keys = [k for k in rows[0] if k not in ("ood", "n")]
    mean = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in keys}
    mean["splits"] = len(rows)
    mean["novelty_beats_knn15_on"] = int(sum(r["auroc_novelty"] > r["auroc_knn15"] for r in rows))
    print("MEAN " + json.dumps(mean))


if __name__ == "__main__":
    main()
