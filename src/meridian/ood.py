"""Reference-calibrated novelty and local projection, shared by both fit sizes."""
from __future__ import annotations
import torch



def _robust_scale(v: torch.Tensor) -> tuple[float, float]:
    med = float(torch.median(v).item())
    mad = max(float((1.4826 * torch.median(torch.abs(v - med))).item()), 1e-6)
    return med, mad


def fit_ood_state(ref_knn_idx: torch.Tensor, ref_knn_dists: torch.Tensor) -> dict:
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
        d_ref = ref_knn_dists.mean(dim=1).clamp_min(1e-12)
        scale = d_ref[ref_knn_idx].mean(dim=1)
        log_scale = torch.log(scale)
        log_iso = torch.log(d_ref / scale)
        st_s = _robust_scale(log_scale)
        st_i = _robust_scale(log_iso)
        nov_self = (log_scale - st_s[0]) / st_s[1] + (log_iso - st_i[0]) / st_i[1]
        return {
            "d_ref": d_ref.detach().cpu(),
            "d_near": ref_knn_dists.min(dim=1).values.detach().cpu(),
            "st_s": st_s,
            "st_i": st_i,
            "null": nov_self.sort().values.detach().cpu(),
            "spread": _robust_scale(nov_self)[1],
        }


def score_ood(q_idx: torch.Tensor, q_dists: torch.Tensor, ood_dev_state: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Continuous novelty and rank-based support in [0, 1]."""
    with torch.no_grad():
        d_q = q_dists.mean(dim=1).clamp_min(1e-12)
        scale = ood_dev_state["d_ref"][q_idx].mean(dim=1)
        st_s, st_i = ood_dev_state["st_s"], ood_dev_state["st_i"]
        novelty = (torch.log(scale) - st_s[0]) / st_s[1] + (torch.log(d_q / scale) - st_i[0]) / st_i[1]

        # Chance a score larger than k independent reference scores
        # would be at least this surprising. Averaged over a continuous
        # null, the unsupported fraction is 1/(k+1). Use a strict rank
        # for ties: a score equal to every reference is unexceptional.
        null = ood_dev_state["null"]
        cdf = torch.searchsorted(null, novelty) / len(null)
        s_in = 1.0 - cdf.pow(q_idx.shape[1])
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
    a, b = jac.unbind(1)
    g00, g11, g01 = a.square().sum(1), b.square().sum(1), (a * b).sum(1)
    trace = g00 + g11
    gap = ((g00 - g11).square() + 4 * g01.square()).sqrt()
    s1 = ((trace + gap) * 0.5).clamp_min(1.e-12).sqrt()
    s2 = ((trace - gap) * 0.5).clamp_min(1.e-12).sqrt()
    return s1, torch.log(s1 / s2)


@torch.no_grad()
def place_queries_with_diagnostics(
    X_q: torch.Tensor,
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
    n, dim = X_q.shape
    k = q_idx.shape[1]
    result = {"Y": X_q.new_empty(n, 2)}
    if return_diagnostics:
        for key in ("novelty", "in_dist_support", "distortion_kl"):
            result[key] = X_q.new_empty(n)
        if compute_ift:
            result["crowding_anisotropy"] = X_q.new_empty(n)
            result["jacobian_norm"] = X_q.new_empty(n)
    # Bound neighbor feature gathers, the pairwise mode kernel and the
    # optional all-landmark comparison independently of the query count.
    chunk_size = min(chunk_size, max(1, (1 << 28) // max(k*dim, 2*k*k)))
    if return_diagnostics:
        chunk_size = min(chunk_size, max(1, (1 << 24) // len(dev_state["Z_ref"])))
    for start in range(0, n, chunk_size):
        sl = slice(start, start + chunk_size)
        x, idx, d = X_q[sl], q_idx[sl], q_dists[sl]
        novelty, support = score_ood(idx, d, ood_dev_state)
        nbr = dev_state["Y_ref"][idx]
        delta_d = d - d[:, :1]
        width = torch.maximum(dev_state["sigma_ref"][idx], delta_d[:, -1:] / 3).clamp_min_(1.e-6)
        weights = torch.exp(-delta_d / width)

        # Initialize in a high-support neighborhood, not in the gap
        # between disjoint modes whose mean may have no support at all.
        r2 = (nbr[:, :, None] - nbr[:, None]).square().sum(3)
        modes = (weights[:, None] / (1.0 + r2 * 0.25)).sum(2).argmax(1)
        mode = nbr[torch.arange(len(idx), device=x.device), modes]
        coherent = weights / (1.0 + (nbr - mode[:, None]).square().sum(2) * 0.15)
        y = (coherent[:, :, None] * nbr).sum(1) / coherent.sum(1, keepdim=True).clamp_min(1.e-8)
        del r2
        for _ in range(n_newton):
            delta = y[:, None] - nbr
            gc = (2 * coherent) / (1.0 + delta.square().sum(2))
            step = (gc[:, :, None] * delta).sum(1) / (gc.sum(1, keepdim=True) + 0.15)
            y = y - 0.85 * step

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
        near, which = d.min(dim=1)
        spacing = ood_dev_state["d_near"][idx.gather(1, which[:, None]).flatten()]
        novel = novel * torch.where(near < spacing, near / spacing.clamp_min(1.e-30), torch.ones_like(near))
        local = (2.0 * radius / move.norm(dim=1).clamp_min(1.e-12)).clamp_max(1.0)
        result["Y"][sl] = y + (novel + (unsupported - novel).clamp_min(0.0) * local)[:, None] * move
        if return_diagnostics:
            result["novelty"][sl] = novelty
            result["in_dist_support"][sl] = support
            result["distortion_kl"][sl] = _distortion(x, result["Y"][sl], dev_state, med_d_macro, R0)
            if compute_ift:
                jac, ani = _local_sensitivity(x, dev_state["X_ref"][idx], delta,
                                              2 * coherent / (1.0 + d2), width, d)
                result["jacobian_norm"][sl] = jac
                result["crowding_anisotropy"][sl] = ani
    return result
