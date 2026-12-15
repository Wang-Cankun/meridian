"""Per-component flat-chart unrolling of developable sheets.

Each connected component of the macro patch graph decides on its own whether it is a bent
flat sheet:

1. The patch graph links two patches when at least two mutual k-NN pairs cross their border.
   Graph shortest paths G estimate intrinsic distances.
2. Three counting arguments decide whether a component is examined at all, before any fit:
   its graph must be rigid in the plane (|E| > 2n - 3; a chain carries no evidence of a
   sheet), sparse enough to be the border graph of a planar tiling (Euler: |E| <= 3n - 6),
   and wider than one local ball (diameter > HOPS; otherwise there is no geometry beyond
   "local" to unroll).
3. A 2D chart Z of the component is fitted to G by stress majorization, first on all pairs
   (to unfold), then on pairs within HOPS graph steps only. A hole or a ragged outline
   lengthens far geodesics but leaves local ones intact, so the chart, unlike G itself, stays
   Euclidean across holes.
4. The chart is trusted through its residual on local pairs,

       e_chart = sum w (|z_i - z_j| - G_ij)^2 / sum w G_ij^2,   w = m_i m_j / G_ij^2,

   corrected for the 2n - 3 degrees of freedom the chart spent, and compared with e_null:
   the same residual in a world that is exactly the flat chart (same graph, edge lengths
   read off the chart). A sheet stays near 0.55 of its own reference at every size, aspect
   ratio and hole tested; a curved (sphere, saddle, helicoid), closed (cylinder, torus),
   thick (ball, skeleton) or high-dimensional component exceeds it. TOL caps the reference
   so that a crumpled chart cannot vouch for itself.
5. The chart is used only where it disagrees with ambient distances (e_bend, same form,
   all pairs): a sheet that is already flat in the input keeps its ambient geometry.

       x     = e_chart / ref,   ref = min(e_null, TOL)
       alpha = max(0, 1 - x^4) * clip(e_bend / ref - 1, 0, 1)
       D     = (1 - alpha) * D_ambient + alpha * D_chart          (within the component)

6. A component that fails because noise links neighbouring layers (at most two planar
   layers' worth of links, |E| <= 6n - 12) gets one more chance on a denoised graph: two
   rounds of k-NN averaging, patches re-fitted and neighbour lists re-ranked there. It is
   charted only if denoising keeps it in one piece (isolated patches aside): a noisy sheet
   stays whole, a cloud that denoising tears apart was never one sheet.
7. Distances between components stay ambient, plus the extra length each side gained by
   unrolling, measured to the patch nearest the other component.

Constants: TOL (cap on the reference residual: 10% rms distortion of local distances), HOPS
(extent of "local"), two mutual pairs per link, two denoising rounds keeping the nearer half
of each neighbour list (in a 16-dimensional random sketch when the input is wider). None
depends on the dataset.

Limit: layers of a sheet closer together than about one patch width cannot be told apart
(at most 384 patches cover the data), e.g. a Swiss roll five times its usual height at
15,000 points.
"""
from __future__ import annotations
import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path, connected_components

TOL = 0.01
HOPS = 3
MIN_MUTUAL = 2
DENOISE_ROUNDS = 2
DENOISE_KEEP = 0.5
SKETCH_DIM = 16


def _pairdist(Z: np.ndarray) -> np.ndarray:
    n = (Z * Z).sum(1)
    D = np.sqrt(np.maximum(n[:, None] + n[None, :] - 2.0 * (Z @ Z.T), 0.0))
    np.fill_diagonal(D, 0.0)
    return D


def _classical_mds2(G: np.ndarray, m: np.ndarray) -> np.ndarray:
    w = m / m.sum()
    G2 = G * G
    r = G2 @ w
    B = -0.5 * (G2 - r[:, None] - r[None, :] + w @ r)
    sw = np.sqrt(w)
    ev, V = np.linalg.eigh(B * (sw[:, None] * sw[None, :]))
    return (V[:, -2:] / sw[:, None]) * np.sqrt(np.maximum(ev[-2:], 1e-12))


def _smacof(G: np.ndarray, W: np.ndarray, Z: np.ndarray, max_iter: int = 100, rtol: float = 1e-4) -> np.ndarray:
    """Weighted stress majorization (Guttman transform), run until the chart stops moving."""
    n = len(G)
    V = -W.copy()
    np.fill_diagonal(V, 0.0)
    np.fill_diagonal(V, -V.sum(1))
    # Pseudo-inverse of a connected graph Laplacian: invert it with the constant mode filled in.
    try:
        Vp = np.linalg.inv(V + 1.0 / n) - 1.0 / n
    except np.linalg.LinAlgError:
        Vp = np.linalg.pinv(V)
    WG = W * G
    for _ in range(max_iter):
        d = _pairdist(Z)
        np.fill_diagonal(d, 1.0)
        B = -WG / np.maximum(d, 1e-12)
        np.fill_diagonal(B, 0.0)
        np.fill_diagonal(B, -B.sum(1))
        Z_new = Vp @ (B @ Z)
        moved = np.sqrt(((Z_new - Z) ** 2).sum() / max((Z_new ** 2).sum(), 1e-30))
        Z = Z_new
        if moved < rtol:
            break
    return Z


def _mutual_patch_counts(nb: torch.Tensor, assign: torch.Tensor, M: int) -> np.ndarray:
    """C[a, b] = number of mutual neighbour pairs with one end in patch a and one in b."""
    N, k = nb.shape
    dev = nb.device
    src = torch.arange(N, device=dev, dtype=torch.long).unsqueeze(1).expand(N, k).reshape(-1)
    dst = nb.reshape(-1)
    keys = torch.minimum(src, dst) * N + torch.maximum(src, dst)
    order = torch.argsort(keys)
    ks = keys[order]
    mi = order[:-1][ks[:-1] == ks[1:]]
    C = torch.zeros(M * M, device=dev, dtype=torch.float32)
    if mi.numel():
        au, av = assign[src[mi]], assign[dst[mi]]
        one = torch.ones(au.shape[0], device=dev, dtype=torch.float32)
        C.scatter_add_(0, au * M + av, one)
        C.scatter_add_(0, av * M + au, one)
    C = C.view(M, M).cpu().numpy()
    np.fill_diagonal(C, 0.0)
    return C


def _denoised_graph(X, knn_idx, assign0, M, chunk=32768):
    """Patch graph of the diffusion-denoised cloud: adjacency, patch centroids, patch sizes."""
    N, k = knn_idx.shape
    dev = X.device
    Xs = X
    if X.shape[1] > SKETCH_DIM:
        gen = torch.Generator(device="cpu").manual_seed(0)
        R = torch.randn(X.shape[1], SKETCH_DIM, generator=gen, dtype=X.dtype) / SKETCH_DIM ** 0.5
        Xs = X @ R.to(dev)
    for _ in range(DENOISE_ROUNDS):
        out = torch.empty_like(Xs)
        for s in range(0, N, chunk):
            out[s:s + chunk] = (Xs[s:s + chunk] + Xs[knn_idx[s:s + chunk]].sum(1)) / (k + 1)
        Xs = out
    assign = assign0.clone()
    for _ in range(2):
        cnt = torch.bincount(assign, minlength=M).to(Xs.dtype)
        active = torch.nonzero(cnt > 0, as_tuple=False).flatten()
        if len(active) == 0:
            break
        c_full = torch.zeros(M, Xs.shape[1], device=dev, dtype=Xs.dtype).index_add_(0, assign, Xs)
        c_act = c_full[active] / cnt[active][:, None]
        for s in range(0, N, chunk):
            assign[s:s + chunk] = active[torch.cdist(Xs[s:s + chunk], c_act).argmin(1)]
    kk = max(2, int(round(DENOISE_KEEP * k)))
    near = torch.empty(N, kk, dtype=torch.long, device=dev)
    for s in range(0, N, chunk):
        d = (Xs[knn_idx[s:s + chunk]] - Xs[s:s + chunk, None]).square().sum(2)
        near[s:s + chunk] = torch.gather(knn_idx[s:s + chunk], 1, d.topk(kk, dim=1, largest=False).indices)
    A_near = _mutual_patch_counts(near, assign, M) >= MIN_MUTUAL
    A_all = _mutual_patch_counts(knn_idx, assign, M) >= MIN_MUTUAL
    # keep the dense raw links only between patches the denoised graph puts within two steps
    H = shortest_path(csr_matrix(A_near.astype(np.float64)), directed=False, unweighted=True)
    A = A_all & (H <= 2)
    cnt = torch.bincount(assign, minlength=M).to(X.dtype)
    c_full = torch.zeros(M, X.shape[1], device=dev, dtype=X.dtype).index_add_(0, assign, X) / cnt.clamp_min(1)[:, None]
    return A, c_full.double().cpu().numpy(), cnt.cpu().numpy().astype(np.float64)


def _chart(A: np.ndarray, edge_len: np.ndarray, D_amb: np.ndarray, m: np.ndarray):
    """Flat chart distances of one component, its blend weight, and the evidence behind it."""
    n = len(m)
    n_edges = int(np.triu(A, 1).sum())
    info = dict(n=n, n_edges=n_edges, e_chart=float("nan"), e_bend=float("nan"), alpha=0.0,
                rigid=n_edges > 2 * n - 3, planar=n_edges <= 3 * n - 6, wide=False)
    if not (info["rigid"] and info["planar"]):
        return None, 0.0, info
    H = shortest_path(csr_matrix(A.astype(np.float64)), directed=False, unweighted=True)
    info["wide"] = bool(H.max() > HOPS)
    if not info["wide"]:
        return None, 0.0, info
    G = shortest_path(csr_matrix(np.where(A, edge_len, 0.0)), directed=False)
    W = np.outer(m, m) / np.maximum(G, 1e-12) ** 2
    np.fill_diagonal(W, 0.0)
    loc = (H <= HOPS) & (H > 0)
    Z = _smacof(G, W, _classical_mds2(G, m))
    Z = _smacof(G, W * loc, Z)
    Dc = _pairdist(Z)
    wl = W * loc
    pairs = int(np.triu(loc, 1).sum())
    dof = max(pairs - (2 * n - 3), 1)
    e_chart = float((wl * (Dc - G) ** 2).sum() / max((wl * G * G).sum(), 1e-30)) * pairs / dof
    Wc = np.outer(m, m) / np.maximum(Dc, 1e-12) ** 2
    np.fill_diagonal(Wc, 0.0)
    e_bend = float((Wc * (D_amb - Dc) ** 2).sum() / max((Wc * Dc * Dc).sum(), 1e-30))
    # Reference: the same residual in a world that is exactly the flat chart (same graph, edge
    # lengths read off the chart). TOL caps it, so a crumpled chart cannot vouch for itself.
    G0 = shortest_path(csr_matrix(np.where(A, Dc, 0.0)), directed=False)
    W0 = np.outer(m, m) / np.maximum(G0, 1e-12) ** 2 * loc
    e_null = float((W0 * (Dc - G0) ** 2).sum() / max((W0 * G0 * G0).sum(), 1e-30)) * pairs / dof
    ref = max(min(e_null, TOL), 1e-12)
    alpha = max(0.0, 1.0 - (e_chart / ref) ** 4) * min(1.0, max(0.0, e_bend / ref - 1.0))
    info.update(e_chart=e_chart, e_bend=e_bend, e_null=e_null, alpha=alpha)
    return Dc, alpha, info


def compute_developable_macro_metric(
    mac_centroids: torch.Tensor,
    mac_assign: torch.Tensor,
    knn_idx: torch.Tensor,
    lm_mass: torch.Tensor,
    X: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float, dict]:
    """Macro landmark distances with every flat-chartable component unrolled.

    Returns (D_macro [M, M] float32, mass-weighted mean alpha, diagnostics). ``diag["alpha_patch"]``
    holds the per-patch blend weight; ``diag["components"]`` the evidence per component.
    """
    dev = mac_centroids.device
    M = mac_centroids.shape[0]
    N, k = knn_idx.shape
    D_amb = _pairdist(mac_centroids.detach().double().cpu().numpy())
    alpha_patch = np.zeros(M)
    diag = {"alpha_geo": 0.0, "components": [], "denoised": False, "unresolved_retry": False}

    def finish(D):
        mass = np.maximum(lm_mass.detach().double().cpu().numpy(), 0.0)
        a = float((alpha_patch * mass).sum() / max(mass.sum(), 1e-12))
        diag["alpha_geo"] = a
        diag["alpha_patch"] = torch.as_tensor(alpha_patch, dtype=torch.float32)
        return torch.as_tensor(D, device=dev, dtype=torch.float32), a, diag

    if M <= 3 or N < 8 or k < 2:
        return finish(D_amb)

    with torch.no_grad():
        A = _mutual_patch_counts(knn_idx, mac_assign, M) >= MIN_MUTUAL
    cnt = np.maximum(torch.bincount(mac_assign, minlength=M).cpu().numpy().astype(np.float64), 1e-3)
    ncomp, lab = connected_components(csr_matrix(A), directed=False)
    D = D_amb.copy()
    charted: list[np.ndarray] = []
    retry: list[np.ndarray] = []
    for ci in range(ncomp):
        ii = np.where(lab == ci)[0]
        if len(ii) < 4:
            continue
        sub = np.ix_(ii, ii)
        Dc, a, info = _chart(A[sub], D_amb[sub], D_amb[sub], cnt[ii])
        info["mass"] = float(cnt[ii].sum() / cnt.sum())
        diag["components"].append(info)
        if a > 0.0:
            alpha_patch[ii] = a
            D[sub] = (1.0 - a) * D_amb[sub] + a * Dc
            charted.append(ii)
        elif info["rigid"] and not info["e_chart"] < TOL and info["n_edges"] <= 6 * len(ii) - 12:
            retry.append(ii)

    if retry and X is not None:
        with torch.no_grad():
            A_d, c_d, cnt_d = _denoised_graph(X, knn_idx, mac_assign, M)
        diag["denoised"] = True
        len_d = _pairdist(c_d)
        unresolved = False
        for ii in retry:
            ii = ii[cnt_d[ii] > 0]
            nsub, sl = connected_components(csr_matrix(A_d[np.ix_(ii, ii)]), directed=False)
            size = np.bincount(sl, minlength=nsub)
            if (size > 1).sum() != 1:
                continue            # denoising tore the component apart: not one sheet
            jj = ii[sl == int(np.argmax(size))]
            sub = np.ix_(jj, jj)
            Dc, a, info = _chart(A_d[sub], len_d[sub], D_amb[sub], cnt_d[jj])
            info["mass"] = float(cnt_d[jj].sum() / cnt_d.sum())
            info["denoised"] = True
            diag["components"].append(info)
            if a > 0.0:
                alpha_patch[jj] = a
                D[sub] = (1.0 - a) * D_amb[sub] + a * Dc
                charted.append(jj)
            else:
                unresolved = True
        diag["unresolved_retry"] = unresolved

    # Between components: ambient distance plus the length each side gained by unrolling,
    # measured from the patch that faces the other component.
    if charted:
        owner = np.full(M, -1)
        for c, ii in enumerate(charted):
            owner[ii] = c
        excess = np.maximum(D - D_amb, 0.0)
        rest = np.where(owner < 0)[0]
        groups = [ii for ii in charted]
        if len(rest):
            # uncharted patches act as single targets
            for ii in charted:
                sub = D_amb[np.ix_(ii, rest)]
                gate = ii[np.argmin(sub, axis=0)]                  # nearest patch of ii to each outside patch
                add = excess[ii[:, None], gate[None, :]]
                D[np.ix_(ii, rest)] = sub + add
                D[np.ix_(rest, ii)] = (sub + add).T
        for a_i in range(len(groups)):
            for b_i in range(a_i + 1, len(groups)):
                ii, jj = groups[a_i], groups[b_i]
                sub = D_amb[np.ix_(ii, jj)]
                gi, gj = np.unravel_index(np.argmin(sub), sub.shape)
                add = excess[ii, ii[gi]][:, None] + excess[jj[gj], jj][None, :]
                D[np.ix_(ii, jj)] = sub + add
                D[np.ix_(jj, ii)] = (sub + add).T
    return finish(D)
