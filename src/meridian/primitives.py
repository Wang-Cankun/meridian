"""Landmark hierarchy, local graph, spectral start and particle-mesh forces."""
from __future__ import annotations
import math
import numpy as np
import torch


def get_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


# ---------------------------------------------------------------------------
# 1. Density-Tempered IVF-Voronoi Hierarchy + Fast Exact IVF k-NN
# ---------------------------------------------------------------------------

def _device_centers(x, first, count, alpha, generator):
    """Sample sequentially on device with independent exponential clocks.

    For nonnegative rates w, argmax(w / Exp(1)) is a categorical draw.
    Buffer only the independent clocks: every probability update uses the
    immediately preceding winner. Keep the random stream on the seeded CPU
    generator, rather than synchronizing device probabilities on every draw.
    """
    n = len(x)
    chosen = torch.empty(count, dtype=torch.long, device=x.device)
    chosen[0] = first
    nearest = x.new_full((n,), torch.inf)
    tiny = torch.finfo(x.dtype).tiny
    for start in range(1, count, 16):
        size = min(count - start, 16)
        raw = torch.rand((size, n), dtype=torch.float64, generator=generator)
        if x.is_cuda:
            raw = raw.to(x.device)
        noise = raw.neg_().log1p_().neg_().to(x).clamp_min_(tiny)
        for j in range(size):
            i = start + j
            point = x.index_select(0, chosen[i-1:i])
            # The dot-product identity can lose every significant digit on
            # tight clouds and repeatedly select the same landmark.
            dist = torch.cdist(x, point, compute_mode='donot_use_mm_for_euclid_dist')
            nearest = torch.minimum(nearest, dist.flatten())
            if alpha == .5:
                weights = nearest
            else:
                # The common scale cancels, avoiding overflow in the power.
                weights = (nearest / nearest.max().clamp_min(tiny)).square().pow(alpha)
            total = weights.sum()
            # Once support is depleted equal rates give a uniform index.
            rates = torch.where(total > 0, weights / total.clamp_min(tiny), 1.)
            chosen[i] = (rates / noise[j]).argmax()
    return chosen


def density_tempered_seeding(
    X: torch.Tensor,
    n_landmarks: int,
    alpha: float = 0.5,
    seed: int = 42,
    n_lloyd: int = 3,
    subsample_cap: int = 200_000,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Density-tempered D^alpha landmark seeding + light Lloyd refinement."""
    N, D = X.shape
    dev = X.device
    M0 = min(n_landmarks, N)
    if M0 < 1 or subsample_cap < 1:
        raise ValueError('Landmark selection requires positive counts')
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError('alpha must be finite and nonnegative')
    gen = torch.Generator(device="cpu").manual_seed(seed)

    if N > subsample_cap:
        sub_idx = torch.randperm(N, generator=gen)[:subsample_cap].to(dev)
        X_sub = X[sub_idx]
    else:
        X_sub = X
    Ns = X_sub.shape[0]
    first = int(torch.randint(0, Ns, (1,), generator=gen).item())
    is_cuda = dev.type == "cuda"
    with torch.no_grad():
        if dev.type == "cpu":
            from ._cpu import draw_centers
            chosen = draw_centers(X_sub, first, M0, alpha, gen)
        else:
            chosen = _device_centers(X_sub, first, M0, alpha, gen)

        centroids = X_sub[torch.as_tensor(chosen, device=dev, dtype=torch.long)].clone()

        if n_lloyd > 0:
            x_sub_cpu64 = X_sub.detach().cpu().double()
            ones_cpu64 = torch.ones(Ns, dtype=torch.float64)
            for _ in range(n_lloyd):
                c_norm = (centroids * centroids).sum(dim=1)
                bs = 16384 if is_cuda else 4096
                a_all = torch.empty(Ns, device=dev, dtype=torch.long)
                for i in range(0, Ns, bs):
                    xb = X_sub[i:i + bs]
                    if dev.type == "cpu":
                        # The row norm cancels when comparing centers.
                        d2 = torch.addmm(c_norm, xb, centroids.T, alpha=-2)
                    else:
                        d2 = (xb * xb).sum(1, keepdim=True) + c_norm.unsqueeze(0) - 2.0 * (xb @ centroids.T)
                    a_all[i:i + bs] = d2.argmin(dim=1)
                # Deterministic float64 reduction on CPU (avoids CUDA float32 index_add_ atomic order jitter)
                a_cpu = a_all.cpu()
                sums_cpu = torch.zeros((M0, D), dtype=torch.float64)
                counts_cpu = torch.zeros(M0, dtype=torch.float64)
                sums_cpu.index_add_(0, a_cpu, x_sub_cpu64)
                counts_cpu.index_add_(0, a_cpu, ones_cpu64)
                nonempty = counts_cpu > 0
                c_new = centroids.detach().cpu().double()
                c_new[nonempty] = sums_cpu[nonempty] / counts_cpu[nonempty].unsqueeze(1)
                centroids = c_new.float().to(dev)

        c_norm = (centroids * centroids).sum(dim=1)
        assign = torch.empty(N, device=dev, dtype=torch.long)
        min_d2 = torch.empty(N, device=dev, dtype=torch.float32)
        bs = 65536 if is_cuda else 8192
        for i in range(0, N, bs):
            xb = X[i:i + bs]
            if dev.type == "cpu":
                md2, a = torch.addmm(c_norm, xb, centroids.T, alpha=-2).min(dim=1)
                md2.add_(xb.square().sum(dim=1))
            else:
                d2 = (xb * xb).sum(1, keepdim=True) + c_norm.unsqueeze(0) - 2.0 * (xb @ centroids.T)
                md2, a = d2.min(dim=1)
            assign[i:i + bs] = a
            min_d2[i:i + bs] = torch.clamp(md2, min=0.0)

    return centroids, assign, min_d2


def build_soft_barycenter_weights(
    X: torch.Tensor,
    centroids: torch.Tensor,
    k_soft: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute sparse soft landmark membership B (top-k_soft nearest centroids per point)."""
    N = X.shape[0]
    M0 = centroids.shape[0]
    k_eff = min(k_soft, M0)
    dev = X.device
    c_norm = (centroids * centroids).sum(dim=1)
    lm_idx = torch.empty((N, k_eff), device=dev, dtype=torch.long)
    B_vals = torch.empty((N, k_eff), device=dev, dtype=torch.float32)
    lm_mass = torch.zeros(M0, device=dev, dtype=torch.float32)
    bs = 65536 if dev.type == "cuda" else 8192

    with torch.no_grad():
        for i in range(0, N, bs):
            xb = X[i:i + bs]
            d2 = torch.clamp((xb * xb).sum(1, keepdim=True) + c_norm.unsqueeze(0) - 2.0 * (xb @ centroids.T), min=0.0)
            vals, idx = torch.topk(d2, k=k_eff, dim=1, largest=False, sorted=True)
            d = torch.sqrt(vals)
            d0 = d[:, 0:1]
            sigma = torch.clamp(d[:, -1:] - d0, min=1e-6)
            w = torch.exp(-((d - d0) / sigma) * 2.0)
            w = w / torch.clamp(w.sum(dim=1, keepdim=True), min=1e-12)
            lm_idx[i:i + bs] = idx
            B_vals[i:i + bs] = w
            lm_mass.scatter_add_(0, idx.reshape(-1), w.reshape(-1))

    return lm_idx, B_vals, lm_mass


def ivf_exact_knn(
    X: torch.Tensor,
    centroids: torch.Tensor,
    assign: torch.Tensor,
    k: int = 15,
    n_probe: int = 16,
    exclude_self: bool = True,
    Q: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blocked exact CUDA k-NN or an inverted-list graph on large CPU fits."""
    dev = X.device
    is_cuda = dev.type == "cuda"
    Q_eff = X if Q is None else Q
    Nq = Q_eff.shape[0]
    N = X.shape[0]
    omit = exclude_self and Q is None
    k = min(k, N - int(omit))
    if k < 1 or n_probe < 1:
        raise ValueError("Expected positive k and n_probe with enough references")
    if not is_cuda and N > 4_000:
        from ._cpu import ivf_knn
        return ivf_knn(X, centroids, assign, Q_eff, k, n_probe, omit)

    # Reference fits are bounded by the atlas size. A coarse-list graph
    # creates false islands on high-dimensional noise; the reference itself
    # needs exact neighbors before it can train a streaming index.
    norm = X.square().sum(1)
    idx = torch.empty((Nq, k), device=dev, dtype=torch.long)
    dist = torch.empty((Nq, k), device=dev, dtype=torch.float32)
    block = min(2048 if is_cuda else 512, max(1, (1 << 28) // N))
    with torch.no_grad():
        for i in range(0, Nq, block):
            b = Q_eff[i:i + block]
            d2 = (b @ X.T).mul_(-2).add_(norm + b.square().sum(1, keepdim=True))
            if omit:
                d2[:, i:i + len(b)].diagonal().fill_(torch.inf)
            val, nn = torch.topk(d2, k, largest=False)
            idx[i:i + block] = nn
            dist[i:i + block] = val.clamp_min_(0).sqrt_()
            del d2
    return idx, dist


# ---------------------------------------------------------------------------
# 2. Local Smooth Affinity Calibration & Symmetrization
# ---------------------------------------------------------------------------

def calibrate_local_affinities(
    knn_dists: torch.Tensor,
    target_perplexity: float | None = None,
    n_iter: int = 24,
    valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-point (rho_i, sigma_i, p_ij) via vectorized binary search."""
    N, k = knn_dists.shape
    dev = knn_dists.device
    if valid is None:
        target: float | torch.Tensor = math.log2(max(k, 2)) if target_perplexity is None else float(target_perplexity)
    else:
        deg = valid.sum(dim=1, keepdim=True).clamp_min(2).float()
        target = torch.log2(deg) if target_perplexity is None else float(target_perplexity)

    with torch.no_grad():
        rho = knn_dists[:, 0].clone()
        delta = torch.clamp(knn_dists - rho.unsqueeze(1), min=0.0)
        lo = torch.full((N, 1), 1e-6, device=dev, dtype=torch.float32)
        if valid is None:
            hi = torch.clamp(delta[:, -1:], min=1e-3) * 10.0
            for _ in range(6):
                val = torch.exp(-delta / hi).sum(dim=1, keepdim=True)
                hi = torch.where(val < target, hi * 4.0, hi)

            for _ in range(n_iter):
                mid = 0.5 * (lo + hi)
                val = torch.exp(-delta / mid).sum(dim=1, keepdim=True)
                lo = torch.where(val < target, mid, lo)
                hi = torch.where(val >= target, mid, hi)

            sigma = 0.5 * (lo + hi).squeeze(1)
            p = torch.clamp(torch.exp(-delta / torch.clamp(sigma.unsqueeze(1), min=1e-8)), min=1e-6, max=1.0)
        else:
            vf = valid.to(delta.dtype)
            d_max = (delta * vf).max(dim=1, keepdim=True).values
            hi = torch.clamp(d_max, min=1e-3) * 10.0
            for _ in range(6):
                val = (torch.exp(-delta / hi) * vf).sum(dim=1, keepdim=True)
                hi = torch.where(val < target, hi * 4.0, hi)

            for _ in range(n_iter):
                mid = 0.5 * (lo + hi)
                val = (torch.exp(-delta / mid) * vf).sum(dim=1, keepdim=True)
                lo = torch.where(val < target, mid, lo)
                hi = torch.where(val >= target, mid, hi)

            sigma = 0.5 * (lo + hi).squeeze(1)
            p_raw = torch.clamp(torch.exp(-delta / torch.clamp(sigma.unsqueeze(1), min=1e-8)), min=1e-6, max=1.0)
            p = torch.where(valid, p_raw, torch.zeros_like(p_raw))
    return rho, sigma, p


def symmetrize_knn_edges(
    knn_idx: torch.Tensor,
    p_dir: torch.Tensor,
    valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuzzy union p_sym = p_ij + p_ji - p_ij * p_ji returning both directions."""
    N, k = knn_idx.shape
    dev = knn_idx.device
    with torch.no_grad():
        src = torch.arange(N, device=dev, dtype=torch.long).unsqueeze(1).expand(N, k).reshape(-1)
        dst = knn_idx.reshape(-1)
        w = p_dir.reshape(-1)
        if valid is not None:
            mask = valid.reshape(-1) & (src != dst)
            src = src[mask]
            dst = dst[mask]
            w = w[mask]
            if src.numel() == 0:
                empty_i = torch.empty(0, device=dev, dtype=torch.long)
                empty_w = torch.empty(0, device=dev, dtype=torch.float32)
                return empty_i, empty_i, empty_w

        u = torch.minimum(src, dst)
        v = torch.maximum(src, dst)
        keys = u * N + v
        order = torch.argsort(keys)
        keys_s = keys[order]
        u_s = u[order]
        v_s = v[order]
        w_s = w[order]

        same_next = torch.zeros(keys_s.shape[0], device=dev, dtype=torch.bool)
        same_next[:-1] = keys_s[:-1] == keys_s[1:]
        same_prev = torch.zeros_like(same_next)
        same_prev[1:] = same_next[:-1]

        w_merged = w_s.clone()
        idx_dup = torch.nonzero(same_next, as_tuple=False).squeeze(1)
        if idx_dup.numel() > 0:
            w1 = w_s[idx_dup]
            w2 = w_s[idx_dup + 1]
            w_merged[idx_dup] = w1 + w2 - w1 * w2

        keep = ~same_prev
        u_u = u_s[keep]
        v_u = v_s[keep]
        w_u = w_merged[keep]

        edge_src = torch.cat([u_u, v_u], dim=0)
        edge_dst = torch.cat([v_u, u_u], dim=0)
        edge_w = torch.cat([w_u, w_u], dim=0)
    return edge_src, edge_dst, edge_w


# ---------------------------------------------------------------------------
# 3. Mass-Weighted Rank-2 Gram Initialization (PCA / Burer-Monteiro)
# ---------------------------------------------------------------------------

def burer_monteiro_init(
    D_macro: torch.Tensor,
    masses: torch.Tensor | None = None,
    init: str = "pca",
    seed: int = 42,
    n_steps: int = 140,
    target_radius: float = 2.0,
) -> torch.Tensor:
    """Mass-weighted rank-2 classical MDS (init='pca') or Burer-Monteiro descent (init='random')."""
    M0 = D_macro.shape[0]
    dev = D_macro.device
    with torch.no_grad():
        D2 = D_macro * D_macro
        if masses is not None:
            w = masses / torch.clamp(masses.sum(), min=1e-12)
        else:
            w = torch.full((M0,), 1.0 / M0, device=dev, dtype=torch.float32)

        row_mean = D2 @ w
        total_mean = (w * row_mean).sum()
        G = -0.5 * (D2 - row_mean.unsqueeze(1) - row_mean.unsqueeze(0) + total_mean)
        G = 0.5 * (G + G.T)
        w_safe = torch.clamp(w, min=0.1 / M0)
        w_safe = w_safe / w_safe.sum()
        sqrt_w = torch.sqrt(w_safe)
        inv_sqrt_w = torch.rsqrt(w_safe)
        G_w = G * (sqrt_w.unsqueeze(1) * sqrt_w.unsqueeze(0))
        G_w = 0.5 * (G_w + G_w.T)

        frob = torch.norm(G_w)
        if float(frob.item()) < 1e-12:
            gen = torch.Generator(device="cpu").manual_seed(seed)
            return torch.randn((M0, 2), generator=gen, dtype=torch.float32).to(dev) * target_radius
        G_norm = G_w / frob

        if init == "pca":
            evals, evecs = torch.linalg.eigh(G_norm)
            top2_val = torch.clamp(evals[-2:], min=1e-9).flip(0)
            top2_vec = evecs[:, -2:].flip(1)
            for c in range(2):
                k_max = int(torch.argmax(torch.abs(top2_vec[:, c])).item())
                if float(top2_vec[k_max, c].item()) < 0:
                    top2_vec[:, c] = -top2_vec[:, c]
            U = top2_vec * torch.sqrt(top2_val).unsqueeze(0)
            Z = U * inv_sqrt_w.unsqueeze(1)
        else:
            gen = torch.Generator(device="cpu").manual_seed(seed)
            U = torch.randn((M0, 2), generator=gen, dtype=torch.float32).to(dev) * 0.1
            v_pow = torch.randn((M0, 1), generator=gen, dtype=torch.float32).to(dev)
            v_pow = v_pow / torch.clamp(torch.norm(v_pow), min=1e-8)
            for _ in range(16):
                v_pow = G_norm @ v_pow
                v_pow = v_pow / torch.clamp(torch.norm(v_pow), min=1e-8)
            lam1 = float(torch.clamp((v_pow.T @ (G_norm @ v_pow)).squeeze(), min=1e-4).item())
            G_scaled = G_norm / lam1

            V = torch.zeros_like(U)
            lr, mom = 0.18, 0.85
            steps_eff = max(n_steps, 160)
            for _ in range(steps_eff):
                U_look = U + mom * V
                grad = 2.0 * (U_look @ (U_look.T @ U_look) - G_scaled @ U_look)
                gn = torch.norm(grad)
                if float(gn.item()) > 5.0:
                    grad = grad * (5.0 / gn)
                V = mom * V - lr * grad
                U = U + V
            Z = U * inv_sqrt_w.unsqueeze(1)
            Z = Z - (w_safe.unsqueeze(1) * Z).sum(dim=0, keepdim=True)

        z_norm = (Z * Z).sum(dim=1)
        zd = torch.sqrt(torch.clamp(z_norm.unsqueeze(1) + z_norm.unsqueeze(0) - 2.0 * (Z @ Z.T), min=0.0))
        med = torch.median(zd[zd > 1e-9]) if (zd > 1e-9).any() else torch.tensor(1.0, device=dev)
        Z = Z * (target_radius / torch.clamp(med, min=1e-6))
    return Z


# ---------------------------------------------------------------------------
# 4. Generalized 2D FFT Smooth Particle-Mesh Repulsion
# ---------------------------------------------------------------------------

def fft_cauchy_repulsion_2d(
    Y: torch.Tensor,
    grid_size: int = 256,
    beta_rep: float = 1.0,
    return_grid: bool = False,
    mass_pt: torch.Tensor | None = None,
    core: bool = False,
    step_size: float = 0.0,
) -> tuple[torch.Tensor, float] | tuple[torch.Tensor, float, dict]:
    """Weighted FFT repulsion normalized by the Cauchy-tail kernel sum.

    With core=True the force denominator uses the mesh spacing h, giving
    a 1/r near field at h << r << 1 without inflating the partition sum or
    changing the far-field exponent. This force is not the derivative of
    the normalizing kernel. The estimator enables it in both phases.
    """
    N = Y.shape[0]
    dev = Y.device
    G = grid_size

    with torch.no_grad():
        if N > 2000:
            sub_y = Y if N <= 200_000 else Y[:: max(1, N // 200_000)]
            if dev.type == "cpu" and Y.dtype == torch.float32:
                from ._cpu import mesh_limits
                ymin, ymax = mesh_limits(sub_y)
            else:
                ymin = torch.quantile(sub_y, 0.0005, dim=0)
                ymax = torch.quantile(sub_y, 0.9995, dim=0)
        else:
            ymin = Y.min(dim=0).values
            ymax = Y.max(dim=0).values
        span = torch.clamp(ymax - ymin, min=1e-3)
        pad = 0.08 * span + 1e-2
        origin = ymin - pad
        extent = span + 2.0 * pad
        width = float(extent.max().item())
        # Coarsest dyadic level whose half-cell fits inside an optimizer
        # step. As steps shrink the solver returns to full precision. A
        # frozen query grid is independent of the training step size.
        if not return_grid:
            while G > 2 and G % 2 == 0 and width <= 2 * step_size * (G // 2 - 1):
                G //= 2
        G2 = 2 * G
        h = width / (G - 1)
        inv_h = 1.0 / h

        if dev.type == "cpu":
            from ._cpu import Mesh
            interpolator = Mesh(Y, origin, inv_h, G, mass_pt)
            if not return_grid and Y.dtype == torch.float32:
                return interpolator.repulsion(h, core, beta_rep)
            rho_pad = interpolator.grid
        else:
            u_raw = (Y[:, 0] - origin[0]) * inv_h
            v_raw = (Y[:, 1] - origin[1]) * inv_h
            du_out = torch.clamp(-u_raw, min=0.0) + torch.clamp(u_raw - (G - 1.0001), min=0.0)
            dv_out = torch.clamp(-v_raw, min=0.0) + torch.clamp(v_raw - (G - 1.0001), min=0.0)
            oob_decay = 1.0 / (1.0 + (du_out * du_out + dv_out * dv_out) * (h * h))
            u = torch.clamp(u_raw, 0.0, G - 1.0001)
            v = torch.clamp(v_raw, 0.0, G - 1.0001)
            ix = u.long()
            iy = v.long()
            fx = u - ix.float()
            fy = v - iy.float()

            w00 = (1.0 - fx) * (1.0 - fy)
            w10 = fx * (1.0 - fy)
            w01 = (1.0 - fx) * fy
            w11 = fx * fy

            grid_flat = torch.zeros(G * G, device=dev, dtype=torch.float32)
            idx00 = ix * G + iy
            idx10 = (ix + 1) * G + iy
            idx01 = ix * G + (iy + 1)
            idx11 = (ix + 1) * G + (iy + 1)
            if mass_pt is not None:
                grid_flat.scatter_add_(0, idx00, w00 * mass_pt)
                grid_flat.scatter_add_(0, idx10, w10 * mass_pt)
                grid_flat.scatter_add_(0, idx01, w01 * mass_pt)
                grid_flat.scatter_add_(0, idx11, w11 * mass_pt)
            else:
                grid_flat.scatter_add_(0, idx00, w00)
                grid_flat.scatter_add_(0, idx10, w10)
                grid_flat.scatter_add_(0, idx01, w01)
                grid_flat.scatter_add_(0, idx11, w11)

            rho_pad = torch.zeros((G2, G2), device=dev, dtype=torch.float32)
            rho_pad[:G, :G] = grid_flat.view(G, G)
        rho_fft = torch.fft.rfft2(rho_pad)

        offs = torch.arange(G2, device=dev, dtype=torch.float32)
        offs = torch.where(offs < G, offs, offs - G2) * h
        dx = offs.unsqueeze(1)
        dy = offs.unsqueeze(0)
        r2 = dx * dx + dy * dy

        K = 1.0 / (1.0 + r2)
        # Scale-free 1/r near-field core softened at live mesh spacing h (pure Cauchy K in Z_part)
        dK = (K / (h * h + r2)) if core else (K * K)

        Phi_grid = torch.fft.irfft2(rho_fft * torch.fft.rfft2(K), s=(G2, G2))[:G, :G]
        Fx_grid = torch.fft.irfft2(rho_fft * torch.fft.rfft2(dx * dK), s=(G2, G2))[:G, :G]
        Fy_grid = torch.fft.irfft2(rho_fft * torch.fft.rfft2(dy * dK), s=(G2, G2))[:G, :G]

        if dev.type == "cpu":
            grad_rep, Z_part = interpolator.gather(Phi_grid, Fx_grid, Fy_grid, beta_rep)
        else:
            Phi_flat = Phi_grid.reshape(-1)
            Fx_flat = Fx_grid.reshape(-1)
            Fy_flat = Fy_grid.reshape(-1)

            phi_i = w00 * Phi_flat[idx00] + w10 * Phi_flat[idx10] + w01 * Phi_flat[idx01] + w11 * Phi_flat[idx11]
            fx_i = (w00 * Fx_flat[idx00] + w10 * Fx_flat[idx10] + w01 * Fx_flat[idx01] + w11 * Fx_flat[idx11]) * oob_decay
            fy_i = (w00 * Fy_flat[idx00] + w10 * Fy_flat[idx10] + w01 * Fy_flat[idx01] + w11 * Fy_flat[idx11]) * oob_decay

            if mass_pt is not None:
                phi_i = phi_i * mass_pt
                fx_i = fx_i * mass_pt
                fy_i = fy_i * mass_pt

            Z_part = float(torch.clamp(phi_i.sum(), min=1e-6).item())
            scale = -4.0 * beta_rep / Z_part
            grad_rep = torch.stack([fx_i * scale, fy_i * scale], dim=1)

        if return_grid:
            grid_state = {
                "origin": origin.clone(),
                "h": h,
                "G": G,
                "Z_part": Z_part,
                "Phi_grid": Phi_grid.clone(),
                "Fx_grid": Fx_grid.clone(),
                "Fy_grid": Fy_grid.clone(),
            }
            return grad_rep, Z_part, grid_state
    return grad_rep, Z_part


def eval_frozen_repulsion_grid(
    y: torch.Tensor,
    grid_state: dict,
    beta_rep: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate frozen repulsive potential, gradient, and diagonal curvature at query y (M, 2)."""
    origin = grid_state["origin"].to(y.device)
    h = grid_state["h"]
    G = grid_state["G"]
    Phi_grid = grid_state["Phi_grid"].to(y.device)
    Fx_grid = grid_state["Fx_grid"].to(y.device)
    Fy_grid = grid_state["Fy_grid"].to(y.device)

    with torch.no_grad():
        inv_h = 1.0 / h
        u_raw = (y[:, 0] - origin[0]) * inv_h
        v_raw = (y[:, 1] - origin[1]) * inv_h
        in_bounds = (u_raw >= 0.0) & (u_raw <= G - 1.0001) & (v_raw >= 0.0) & (v_raw <= G - 1.0001)
        u = torch.clamp(u_raw, 0.0, G - 1.0001)
        v = torch.clamp(v_raw, 0.0, G - 1.0001)
        ix = u.long()
        iy = v.long()
        fx = u - ix.float()
        fy = v - iy.float()

        w00 = (1.0 - fx) * (1.0 - fy)
        w10 = fx * (1.0 - fy)
        w01 = (1.0 - fx) * fy
        w11 = fx * fy

        idx00 = ix * G + iy
        idx10 = (ix + 1) * G + iy
        idx01 = ix * G + (iy + 1)
        idx11 = (ix + 1) * G + (iy + 1)

        Phi_f = Phi_grid.reshape(-1)
        Fx_f = Fx_grid.reshape(-1)
        Fy_f = Fy_grid.reshape(-1)

        phi = w00 * Phi_f[idx00] + w10 * Phi_f[idx10] + w01 * Phi_f[idx01] + w11 * Phi_f[idx11]
        gx_f = w00 * Fx_f[idx00] + w10 * Fx_f[idx10] + w01 * Fx_f[idx01] + w11 * Fx_f[idx11]
        gy_f = w00 * Fy_f[idx00] + w10 * Fy_f[idx10] + w01 * Fy_f[idx01] + w11 * Fy_f[idx11]

        phi = torch.where(in_bounds, phi, torch.zeros_like(phi))
        gx_f = torch.where(in_bounds, gx_f, torch.zeros_like(gx_f))
        gy_f = torch.where(in_bounds, gy_f, torch.zeros_like(gy_f))
        grad_phi = -2.0 * torch.stack([gx_f, gy_f], dim=1)
        curv = torch.clamp(2.0 * phi, min=0.0)
    return phi, grad_phi, curv
