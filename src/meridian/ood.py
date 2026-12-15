"""Reference-calibrated novelty and local projection, shared by both fit sizes."""
from __future__ import annotations
import torch



def _robust_scale(v: torch.Tensor) -> tuple[float, float]:
    med = float(torch.median(v).item())
    mad = max(float((1.4826 * torch.median(torch.abs(v - med))).item()), 1e-6)
    return med, mad


def fit_ood_state(
    ref_knn_idx: torch.Tensor,
    ref_knn_dists: torch.Tensor,
    valid: torch.Tensor | None = None,
) -> dict:
    """Calibrate novelty on the reference's own leave-one-out neighbour distances.

    Two statistics, both read off the neighbour graph that already exists:

        scale_i     = mean over i's neighbours j of d_j      (how sparse is the neighbourhood)
        isolation_i = d_i / scale_i                          (how far is i from it, relative to that)

    with d_i the mean distance from i to its k nearest reference rows. Their logarithms are
    close to uncorrelated across the reference (|r| < 0.2 on every benchmark), and their
    product is the plain k-NN distance d_i. Novelty standardizes each by its own reference
    median and spread and adds them, so that a sparse neighbourhood and a point standing
    apart from its neighbourhood count as two separate, equally weighted pieces of evidence;
    the plain distance instead weights each by how widely it happens to vary in the reference.
    """
    with torch.no_grad():
        if valid is None:
            d_ref = ref_knn_dists.mean(dim=1).clamp_min(1e-12)
            scale = d_ref[ref_knn_idx].mean(dim=1)
            d_near = ref_knn_dists.min(dim=1).values
        else:
            vf = valid.to(ref_knn_dists.dtype)
            cnt = vf.sum(dim=1)
            has = cnt > 0
            raw_mean = (ref_knn_dists * vf).sum(dim=1) / cnt.clamp_min(1.0)
            fallback = float(torch.median(raw_mean[has]).item()) if has.any() else 1.0
            d_ref = torch.where(has, raw_mean, torch.full_like(raw_mean, fallback)).clamp_min(1e-12)
            raw_scale = (d_ref[ref_knn_idx] * vf).sum(dim=1) / cnt.clamp_min(1.0)
            scale = torch.where(has, raw_scale, d_ref).clamp_min(1e-12)
            d_masked = torch.where(valid, ref_knn_dists, torch.full_like(ref_knn_dists, float("inf")))
            d_near_raw = d_masked.min(dim=1).values
            d_near = torch.where(has, d_near_raw, torch.zeros_like(d_near_raw))
        log_scale = torch.log(scale)
        log_iso = torch.log(d_ref / scale)
        st_s = _robust_scale(log_scale)
        st_i = _robust_scale(log_iso)
        nov_self = (log_scale - st_s[0]) / st_s[1] + (log_iso - st_i[0]) / st_i[1]
        return {
            "d_ref": d_ref.detach().cpu(),
            "d_near": d_near.detach().cpu(),
            "st_s": st_s,
            "st_i": st_i,
            "null": nov_self.sort().values.detach().cpu(),
            "spread": _robust_scale(nov_self)[1],
        }


def score_ood(
    q_idx: torch.Tensor,
    q_dists: torch.Tensor,
    ood_dev_state: dict,
    valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Continuous novelty and rank-based support in [0, 1]."""
    with torch.no_grad():
        if valid is None:
            d_q = q_dists.mean(dim=1).clamp_min(1e-12)
            scale = ood_dev_state["d_ref"][q_idx].mean(dim=1)
            k_pow: int | torch.Tensor = q_idx.shape[1]
        else:
            vf = valid.to(q_dists.dtype)
            cnt = vf.sum(dim=1)
            has = cnt > 0
            med_ref = float(torch.median(ood_dev_state["d_ref"]).item())
            raw_dq = (q_dists * vf).sum(dim=1) / cnt.clamp_min(1.0)
            d_q = torch.where(has, raw_dq, torch.full_like(raw_dq, med_ref)).clamp_min(1e-12)
            raw_sc = (ood_dev_state["d_ref"][q_idx] * vf).sum(dim=1) / cnt.clamp_min(1.0)
            scale = torch.where(has, raw_sc, torch.full_like(raw_sc, med_ref)).clamp_min(1e-12)
            k_pow = cnt.clamp_min(1.0)
        st_s, st_i = ood_dev_state["st_s"], ood_dev_state["st_i"]
        novelty = (torch.log(scale) - st_s[0]) / st_s[1] + (torch.log(d_q / scale) - st_i[0]) / st_i[1]

        # Chance a score larger than k independent reference scores
        # would be at least this surprising. Averaged over a continuous
        # null, the unsupported fraction is 1/(k+1). Use a strict rank
        # for ties: a score equal to every reference is unexceptional.
        null = ood_dev_state["null"]
        cdf = torch.searchsorted(null, novelty) / len(null)
        s_in = 1.0 - cdf.pow(k_pow)
        if valid is not None and not bool(has.all()):
            # A precomputed query row with zero edges has no reference neighbors:
            # mark it strictly novel (above the entire reference null) with zero support.
            empty_nov = float(null[-1].item()) + 2.0 * max(float(ood_dev_state["spread"]), 1e-3)
            novelty = torch.where(has, novelty, torch.full_like(novelty, empty_nov))
            s_in = torch.where(has, s_in, torch.zeros_like(s_in))
        return novelty, s_in


def fit_open_space(Y_ref: torch.Tensor, patch: torch.Tensor, n_patch: int, grid: int = 256) -> torch.Tensor:
    """For every reference row, the move that takes its patch to the nearest open space.

    The fitted map is rasterized; a Euclidean distance transform gives each empty cell its
    clearance from the nearest fitted point. A patch whose rows lie within radius r of its
    center (median) is sent to the closest cell whose clearance is at least 2 r, so that a
    novel query placed near that patch lands beside the island it resembles, one radius
    clear of it, instead of on top of it. Rows of one patch share one move: a group of new
    points keeps its shape and no point is dragged along a ray of its own.
    """
    if Y_ref.shape[1] != 2:
        from ._nd import fit_open_space_nd
        return fit_open_space_nd(Y_ref, patch, n_patch)
    from scipy.ndimage import distance_transform_edt

    dev = Y_ref.device
    with torch.no_grad():
        cnt = torch.bincount(patch, minlength=n_patch).to(Y_ref.dtype)
        center = torch.zeros(n_patch, 2, device=dev, dtype=Y_ref.dtype).index_add_(0, patch, Y_ref) / cnt.clamp_min(1)[:, None]
        # Median distance of a patch's rows from its center: its footprint on the map.
        dist = (Y_ref - center[patch]).norm(dim=1)
        order = torch.argsort(dist)
        order = order[torch.argsort(patch[order], stable=True)]
        first = torch.cumsum(cnt.long(), 0) - cnt.long()
        mid = (first + (cnt.long() // 2)).clamp_max(len(dist) - 1)
        radius = torch.where(cnt > 0, dist[order][mid], torch.zeros_like(cnt))
        lo = Y_ref.min(dim=0).values
        hi = Y_ref.max(dim=0).values
        span = float((hi - lo).max().clamp_min(1e-6))
        need = 2.0 * radius
        # Raster with room around the map for the largest clearance asked for.
        pad = 0.05 * span + float(need.max()) * 1.5
        cell = (span + 2.0 * pad) / grid
        origin = lo - pad
        ij = ((Y_ref - origin) / cell).long().clamp_(0, grid - 1)
        occ = torch.zeros(grid * grid, dtype=torch.bool, device=dev)
        occ[ij[:, 0] * grid + ij[:, 1]] = True
        clear = distance_transform_edt(~occ.view(grid, grid).cpu().numpy()) * cell
        clear = torch.as_tensor(clear, device=dev, dtype=Y_ref.dtype).reshape(-1)
        axis = (torch.arange(grid, device=dev, dtype=Y_ref.dtype) + 0.5) * cell
        cx = (origin[0] + axis).repeat_interleave(grid)
        cy = (origin[1] + axis).repeat(grid)
        target = center.clone()
        for a in range(0, n_patch, 64):
            b = min(a + 64, n_patch)
            d2 = (cx[None, :] - center[a:b, 0:1]).square() + (cy[None, :] - center[a:b, 1:2]).square()
            d2 = d2.masked_fill(clear[None, :] < need[a:b, None], float("inf"))
            best = d2.argmin(dim=1)
            ok = torch.isfinite(d2.gather(1, best[:, None])).flatten()
            target[a:b] = torch.where(ok[:, None], torch.stack([cx[best], cy[best]], 1), center[a:b])
        return (target - center)[patch]


def _distortion(x, y, state, input_scale, map_scale):
    """Mass-weighted Bernoulli KL over all landmark correspondences."""
    def prob(a, b, scale):
        d2 = torch.addmm(b.square().sum(1), a, b.T, alpha=-2)
        d2.add_(a.square().sum(1, keepdim=True)).clamp_min_(0)
        return (1.0 + d2 / max(scale * scale, 1.e-12)).reciprocal_()

    p = prob(x, state["mac_c"], input_scale)
    q = prob(y, state["Z_ref"], map_scale)
    eps = torch.finfo(p.dtype).eps
    loss = p * torch.log((p + eps) / (q + eps)) + (1-p) * torch.log(
        (1 - p + eps) / (1 - q + eps))
    mass = state["m_tilde"]
    return loss @ (mass / mass.sum().clamp_min(1.e-12))


def _local_sensitivity(x, features, delta, curvature, scale, d):
    """Gauss-Newton sensitivity of the local mode, not of the novelty rank.

    Treat neighbors, mode selection, widths and radial extrapolation as
    fixed. Never materialize a feature-by-feature matrix per query.
    """
    w = curvature / (scale * d).clamp_min(1.e-8)
    jac = torch.bmm((w[:, :, None] * delta).transpose(1, 2), x[:, None] - features)
    jac /= (curvature.sum(1) + 0.15)[:, None, None]
    if jac.shape[1] == 2:
        a, b = jac.unbind(1)
        g00, g11, g01 = a.square().sum(1), b.square().sum(1), (a * b).sum(1)
        trace = g00 + g11
        gap = ((g00 - g11).square() + 4 * g01.square()).sqrt()
        s1 = ((trace + gap) * 0.5).clamp_min(1.e-12).sqrt()
        s2 = ((trace - gap) * 0.5).clamp_min(1.e-12).sqrt()
        return s1, torch.log(s1 / s2)
    gram = torch.bmm(jac, jac.transpose(1, 2))
    evals = torch.linalg.eigvalsh(gram).clamp_min(1.e-12).sqrt()
    s1 = evals[:, -1]
    s_min = evals[:, 0]
    return s1, torch.log(s1 / s_min)


def _distortion_from_dist(d_in, y, state, input_scale, map_scale):
    """Mass-weighted Bernoulli KL when input landmark distances are supplied directly."""
    p = (1.0 + (d_in / max(input_scale, 1.e-6)).square()).reciprocal_()
    b = state["Z_ref"]
    d2 = torch.addmm(b.square().sum(1), y, b.T, alpha=-2)
    d2.add_(y.square().sum(1, keepdim=True)).clamp_min_(0)
    q = (1.0 + d2 / max(map_scale * map_scale, 1.e-12)).reciprocal_()
    eps = torch.finfo(p.dtype).eps
    loss = p * torch.log((p + eps) / (q + eps)) + (1 - p) * torch.log(
        (1 - p + eps) / (1 - q + eps))
    mass = state["m_tilde"]
    return loss @ (mass / mass.sum().clamp_min(1.e-12))


@torch.no_grad()
def place_queries_with_diagnostics(
    X_q: torch.Tensor | None,
    q_idx: torch.Tensor,
    q_dists: torch.Tensor,
    dev_state: dict,
    ood_dev_state: dict,
    med_d_macro: float,
    R0: float,
    n_newton: int = 10,
    compute_ift: bool = False,
    return_diagnostics: bool = True,
    chunk_size: int = 4096,
    q_valid: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Project independent queries without changing any reference coordinates.

    Optimize a robust local mode first. An unsupported query then takes the
    move of the reference patches it sits among towards their nearest open
    space, in proportion to its lack of support; never a blend with the
    center of the map. Macro distortion and local sensitivity are
    observations, not inputs to the placement rule.
    """
    if n_newton < 0 or chunk_size < 1:
        raise ValueError("Expected nonnegative n_newton and positive chunk_size")
    n, k = q_idx.shape
    dim = X_q.shape[1] if X_q is not None else 1
    out_dim = dev_state["Y_ref"].shape[1]
    dev = q_dists.device
    has_features = X_q is not None and dev_state.get("X_ref") is not None
    result = {"Y": q_dists.new_empty(n, out_dim)}
    if return_diagnostics:
        for key in ("novelty", "in_dist_support", "distortion_kl"):
            result[key] = q_dists.new_empty(n)
        if compute_ift and has_features:
            result["crowding_anisotropy"] = q_dists.new_empty(n)
            result["jacobian_norm"] = q_dists.new_empty(n)
    if n == 0:
        return result
    # Bound neighbor feature gathers, the pairwise mode kernel and the
    # optional all-landmark comparison independently of the query count.
    chunk_size = min(chunk_size, max(1, (1 << 28) // max(k*dim, 2*k*k)))
    if return_diagnostics:
        chunk_size = min(chunk_size, max(1, (1 << 24) // len(dev_state["Z_ref"])))
    for start in range(0, n, chunk_size):
        sl = slice(start, start + chunk_size)
        x = X_q[sl] if X_q is not None else None
        idx, d = q_idx[sl], q_dists[sl]
        v_sl = q_valid[sl] if q_valid is not None else None
        novelty, support = score_ood(idx, d, ood_dev_state, valid=v_sl)
        nbr = dev_state["Y_ref"][idx]
        delta_d = d - d[:, :1]
        if v_sl is not None:
            vf = v_sl.to(d.dtype)
            d_span = (delta_d * vf).max(dim=1, keepdim=True).values
        else:
            d_span = delta_d[:, -1:]
        sharp = bool(dev_state.get("atlas_sharp", False))
        if sharp:
            from .primitives import calibrate_local_affinities
            _, sigma_q, weights = calibrate_local_affinities(d, valid=v_sl)
            width = sigma_q[:, None].clamp_min(1.e-6)
        else:
            width = torch.maximum(dev_state["sigma_ref"][idx], d_span / 3).clamp_min_(1.e-6)
            weights = torch.exp(-delta_d / width)
        if v_sl is not None:
            weights = torch.where(v_sl, weights, torch.zeros_like(weights))
            # Ensure isolated query rows still have a finite unit fallback weight on col 0
            empty_row = weights.sum(dim=1, keepdim=True) <= 1e-12
            if empty_row.any():
                weights = torch.where(empty_row, torch.cat([torch.ones_like(weights[:, :1]), torch.zeros_like(weights[:, 1:])], dim=1), weights)

        # Initialize in a high-support neighborhood, not in the gap
        # between disjoint modes whose mean may have no support at all.
        r2 = (nbr[:, :, None] - nbr[:, None]).square().sum(3)
        if sharp:
            if k > 1:
                # Estimate local 2D scale from strictly distinct neighbor pairs so
                # duplicate or coincident atlas twins cannot collapse h2 to zero.
                r2_max = r2.amax(dim=(1, 2))
                tol = (r2_max * 1e-12).clamp_min(1e-24)[:, None, None]
                distinct_r2 = torch.where(r2 > tol, r2, torch.full_like(r2, float("inf")))
                nn_r2 = distinct_r2.min(dim=2).values
                fin_nn = torch.isfinite(nn_r2)
                cnt_nn = fin_nn.sum(dim=1)
                # Smooth harmonic mean of distinct nearest-neighbor squared spacings:
                # strictly scale-invariant, outlier-resistant, and Lipschitz across seams.
                inv_sum = torch.where(fin_nn, 1.0 / nn_r2.clamp_min(1e-12), torch.zeros_like(nn_r2)).sum(dim=1)
                h2_hm = cnt_nn.clamp_min(1).to(r2.dtype) / inv_sum.clamp_min(1e-12)
                fallback = torch.where(r2_max > 1e-12, r2_max, torch.ones_like(r2_max))
                h2 = torch.where(cnt_nn > 0, h2_hm, fallback).clamp_min(1e-12)
            else:
                h2 = torch.ones(len(idx), device=dev, dtype=r2.dtype)
            # Anchor on the closest high-D atlas neighbor with strictly dimensionless
            # local scale r^2 / h2 (invariant to embedding scale Y -> c * Y).
            mode = nbr[:, 0]
            coherent = weights / (1.0 + (nbr - mode[:, None]).square().sum(2) / h2[:, None])
            y = (coherent[:, :, None] * nbr).sum(1) / coherent.sum(1, keepdim=True).clamp_min(1.e-12)
            del r2
            # Exact majorization-minimization (Weiszfeld) iterations for weighted Cauchy
            # loss: unconditionally contractive convex combination with zero damping constants.
            for _ in range(n_newton):
                delta = y[:, None] - nbr
                gc = coherent / (1.0 + delta.square().sum(2) / h2[:, None])
                y = (gc[:, :, None] * nbr).sum(1) / gc.sum(1, keepdim=True).clamp_min(1.e-12)
            delta = y[:, None] - nbr
            d2 = delta.square().sum(2)
            move = (coherent[:, :, None] * dev_state["shift_ref"][idx]).sum(1) / coherent.sum(1, keepdim=True).clamp_min(1.e-12)
            # Finite-variance coherent weight (1/(1+d^2/h2)^2 tail) so radius stays
            # bounded by the local coherent mode even beside a manifold seam.
            w = coherent / (1.0 + d2 / h2[:, None])
        else:
            h2 = None
            modes = (weights[:, None] / (1.0 + r2 * 0.25)).sum(2).argmax(1)
            mode = nbr[torch.arange(len(idx), device=dev), modes]
            coherent = weights / (1.0 + (nbr - mode[:, None]).square().sum(2) * 0.15)
            y = (coherent[:, :, None] * nbr).sum(1) / coherent.sum(1, keepdim=True).clamp_min(1.e-8)
            del r2
            if out_dim == 2:
                for _ in range(n_newton):
                    delta = y[:, None] - nbr
                    gc = (2 * coherent) / (1.0 + delta.square().sum(2))
                    step = (gc[:, :, None] * delta).sum(1) / (gc.sum(1, keepdim=True) + 0.15)
                    y = y - 0.85 * step
            else:
                from ._nd import damped_newton_step_nd
                gs = dev_state.get("grid_state")
                b_rep = float(dev_state.get("beta_eq", 0.0))
                for _ in range(n_newton):
                    y = damped_newton_step_nd(y, nbr, coherent, grid_state=gs, beta_rep=b_rep)
            delta = y[:, None] - nbr
            d2 = delta.square().sum(2)
            move = (coherent[:, :, None] * dev_state["shift_ref"][idx]).sum(1) / coherent.sum(1, keepdim=True).clamp_min(1.e-8)
            w = weights / (1.0 + d2)
        radius = ((w * d2).sum(1) / w.sum(1).clamp_min(1.e-12)).sqrt()
        # How far along the way to open space. A query no better supported than the least
        # supported of its k neighbours (chance quantile ** k = 1 - support for an ordinary
        # row) takes a local step of at most two neighbourhood radii. One that out-scores
        # a whole patch's worth of fitted rows (chance quantile ** n for a patch of n rows)
        # goes all the way. In a streaming fit the rows streamed through the atlas are the
        # fitted rows: none of them is novel, and a later query is only once it out-scores
        # every one of them, fully so one reference spread beyond.
        unsupported = 1.0 - support
        if "stream_max" in dev_state:
            novel = ((novelty - dev_state["stream_max"]) / ood_dev_state["spread"]).clamp(0.0, 1.0)
            dev_state["stream_seen"] = torch.maximum(dev_state["stream_seen"], novelty.max())
        else:
            novel = unsupported.pow(max(dev_state["patch_size"] / k, 1.0))
        # A query that coincides with a fitted row is that row, whatever its score, and
        # stays with it; continuously so as it comes closer to a fitted row than that row
        # is to any other fitted row.
        if v_sl is not None:
            d_fin = torch.where(v_sl, d, torch.full_like(d, float("inf")))
            near, which = d_fin.min(dim=1)
            near = torch.where(torch.isfinite(near), near, torch.zeros_like(near))
        else:
            near, which = d.min(dim=1)
        spacing = ood_dev_state["d_near"][idx.gather(1, which[:, None]).flatten()]
        novel = novel * torch.where(near < spacing, near / spacing.clamp_min(1.e-30), torch.ones_like(near))
        local = (2.0 * radius / move.norm(dim=1).clamp_min(1.e-12)).clamp_max(1.0)
        y_placed = y + (novel + (unsupported - novel).clamp_min(0.0) * local)[:, None] * move
        empty_q = (v_sl.sum(dim=1) == 0) if v_sl is not None else None
        if empty_q is not None and bool(empty_q.any()):
            # Place completely disconnected precomputed query rows in open space outside the
            # reference map, invariant to reference row order (never collapsing onto Y_ref[0]).
            y_ref = dev_state["Y_ref"]
            y_mean = y_ref.mean(dim=0)
            y_rad = (y_ref - y_mean[None, :]).norm(dim=1).max().clamp_min(1.0)
            e0 = torch.zeros_like(y_mean)
            e0[0] = 1.0
            open_pt = y_mean + (1.25 * y_rad) * e0
            y_placed = torch.where(empty_q[:, None], open_pt[None, :].expand_as(y_placed), y_placed)
        result["Y"][sl] = y_placed
        if return_diagnostics:
            result["novelty"][sl] = novelty
            result["in_dist_support"][sl] = support
            if x is not None and dev_state.get("mac_c") is not None:
                result["distortion_kl"][sl] = _distortion(x, result["Y"][sl], dev_state, med_d_macro, R0)
            elif dev_state.get("D_macro") is not None and dev_state.get("macro_assign") is not None:
                # Triangle bound from nearest reference patch to every landmark
                p_near = dev_state["macro_assign"][idx[:, 0]]
                d_in = dev_state["D_macro"][p_near] + near[:, None]
                if empty_q is not None and bool(empty_q.any()):
                    d_far = torch.full_like(d_in, max(float(med_d_macro), 1.0) * 10.0)
                    d_in = torch.where(empty_q[:, None], d_far, d_in)
                result["distortion_kl"][sl] = _distortion_from_dist(d_in, result["Y"][sl], dev_state, med_d_macro, R0)
            else:
                result["distortion_kl"][sl] = 0.0
            if compute_ift and has_features:
                curv_denom = (h2[:, None] + d2) if h2 is not None else (1.0 + d2)
                jac, ani = _local_sensitivity(x, dev_state["X_ref"][idx], delta,
                                              2 * coherent / curv_denom, width, d)
                result["jacobian_norm"][sl] = jac
                result["crowding_anisotropy"][sl] = ani
    return result
