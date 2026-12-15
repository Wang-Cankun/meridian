"""CPU kernels for MERIDIAN. CUDA never imports or compiles this module.

A row owns its output. There are no competing writes to neighbors, including
for a symmetric graph: both directed edges are already in the input. Numba
caches machine code on the first call, as in umap-learn.
"""
from __future__ import annotations

import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads
from scipy.sparse import csr_matrix
import torch


def _compute(kernel, *args):
    # Respect a caller's PyTorch thread limit. Numba masks its worker pool
    # per calling thread, so restore the mask even when compilation fails.
    previous = get_num_threads()
    limit = torch.get_num_threads()
    if previous <= limit:
        return kernel(*args)
    set_num_threads(limit)
    try:
        return kernel(*args)
    finally:
        set_num_threads(previous)


# Pairwise reduction and multiply-add contraction allow SIMD over features.
# Numba inlines this function: the flags must be on each compiled caller.
# Do not enable full fastmath: empty heaps use +inf as a sentinel.
_DISTANCE_FLAGS = {'reassoc', 'contract'}


@njit(inline='always')
def _squared_distance(a, b):
    value = np.float32(0.0)
    for d in range(len(a)):
        delta = a[d] - b[d]
        value += delta * delta
    return value


@njit(cache=True, parallel=True, fastmath=_DISTANCE_FLAGS)
def _update_nearest(x, centers, nearest):
    """Update all nearest distances once for a block of accepted centers."""
    for i in prange(len(x)):
        best = nearest[i]
        for j in range(len(centers)):
            best = min(best, _squared_distance(x[i], centers[j]))
        nearest[i] = best


@njit(cache=True, fastmath=_DISTANCE_FLAGS)
def _accept_centers(x, nearest, proposals, uniforms, alpha):
    accepted = np.empty_like(proposals)
    count = 0
    for t, i in enumerate(proposals):
        # A stale distance is an upper bound: only the centers accepted
        # since the last update can lower this proposal's probability.
        best = nearest[i]
        for j in range(count):
            best = min(best, _squared_distance(x[i], x[accepted[j]]))
        if best == nearest[i] or uniforms[t] < (best / nearest[i]) ** alpha:
            accepted[count] = i
            count += 1
    return accepted[:count]


def draw_centers(x, first, count, alpha, generator):
    """Exact sequential density-tempered draws, with batched distance updates.

    Propose from the last updated weights and accept with probability
    new_weight / old_weight. Accepted points thus follow the current density,
    not a stale approximation. The first proposal of every block is accepted;
    a cloud of identical points cannot stall the loop.
    """
    points = x.contiguous().numpy()
    nearest = np.full(len(x), np.inf, dtype=np.float32)
    chosen = np.empty(count, dtype=np.int64)
    chosen[0] = first
    start, stop = 0, 1
    while stop < count:
        _compute(_update_nearest, points, points[chosen[start:stop]], nearest)
        if alpha == 0.5:
            weights = np.sqrt(nearest)
        else:
            # Scaling cancels in the CDF. Keep large exponents finite.
            weights = np.power(nearest.astype(np.float64) / max(float(nearest.max()), 1e-30), alpha)
        cdf = np.cumsum(weights, dtype=np.float64)
        if cdf[-1] <= 1e-12:
            chosen[stop:] = torch.randint(len(x), (count - stop,), generator=generator).numpy()
            break
        # The block size changes work, not the sampling distribution.
        n = min(count - stop, 64)
        u, v = torch.rand((2, n), generator=generator, dtype=torch.float64).numpy()
        targets = np.minimum(u * cdf[-1], np.nextafter(cdf[-1], 0.0))
        proposals = np.searchsorted(cdf, targets, side='right')
        accepted = _accept_centers(points, nearest, proposals, v, alpha)
        start, stop = stop, stop + len(accepted)
        chosen[start:stop] = accepted
    return chosen


@njit(inline='always')
def _sift_down(ids, d2, length):
    """Repair the max heap after replacing the farthest neighbor."""
    i = 0
    while 2 * i + 1 < length:
        j = 2 * i + 1
        if j + 1 < length and d2[j + 1] > d2[j]:
            j += 1
        if d2[i] >= d2[j]:
            break
        ids[i], ids[j] = ids[j], ids[i]
        d2[i], d2[j] = d2[j], d2[i]
        i = j


@njit(inline='always')
def _sort_heap(ids, d2):
    for j in range(len(ids) - 1, 0, -1):
        ids[0], ids[j] = ids[j], ids[0]
        d2[0], d2[j] = d2[j], d2[0]
        _sift_down(ids, d2, j)
    for j in range(len(ids)):
        d2[j] = np.sqrt(d2[j])


@njit(cache=True, parallel=True, fastmath=_DISTANCE_FLAGS)
def _scan_lists(x, order, offsets, q, probes, k, exclude_self):
    """Search exact Euclidean distances inside the query's own IVF probes."""
    idx = np.zeros((len(q), k), dtype=np.int64)
    dist = np.full((len(q), k), np.inf, dtype=np.float32)
    for i in prange(len(q)):
        ids, d2 = idx[i], dist[i]
        available = 0
        for c in probes[i]:
            available += offsets[c + 1] - offsets[c]
        # Sparse or empty cells (e.g., duplicates) must still return k neighbors.
        full = available < k + int(exclude_self)
        for p in range(1 if full else probes.shape[1]):
            c = probes[i, p]
            start = 0 if full else offsets[c]
            stop = len(x) if full else offsets[c + 1]
            for j in range(start, stop):
                if exclude_self and order[j] == i:
                    continue
                val = _squared_distance(q[i], x[j])
                if val < d2[0]:
                    d2[0] = val
                    ids[0] = order[j]
                    _sift_down(ids, d2, k)
        _sort_heap(ids, d2)
    return idx, dist


def ivf_knn(x, centers, assignment, q, k, n_probe, exclude_self):
    """Contiguous inverted lists, searched per query rather than per center."""
    if k <= 0 or n_probe <= 0:
        raise ValueError('k and n_probe must be positive')
    # At k^2 >= N a dense scan is cheaper than neighbor-of-neighbor search.
    n_probe = len(centers) if exclude_self and k*k >= len(x) else min(n_probe, len(centers))
    order = np.argsort(assignment.numpy(), kind='stable')
    counts = np.bincount(assignment.numpy(), minlength=len(centers))
    offsets = np.r_[0, np.cumsum(counts)]
    probes = torch.empty((len(q), n_probe), dtype=torch.long)
    norms = centers.square().sum(1)
    for start in range(0, len(q), 4096):
        sl = slice(start, start + 4096)
        # The query norm is common to every center and cancels in the ranking.
        d2 = torch.addmm(norms, q[sl], centers.T, alpha=-2)
        probes[sl] = d2.topk(n_probe, largest=False, sorted=False).indices
    idx, dist = _compute(_scan_lists, np.ascontiguousarray(x.numpy()[order]), order,
                         offsets, np.ascontiguousarray(q.numpy()), probes.numpy(), k, exclude_self)
    if exclude_self and n_probe < len(centers):
        idx, dist = _compute(_refine, np.ascontiguousarray(x.numpy()), idx)
    return torch.from_numpy(idx), torch.from_numpy(dist)


@njit(cache=True, parallel=True)
def _attraction(y, offsets, indices, weights):
    """Same Cauchy and pseudo-Huber force as the tensor implementation."""
    out = np.empty_like(y)
    one = np.float32(1.0)
    tail = np.float32(0.01)
    for i in prange(len(y)):
        x0, y0 = y[i]
        fx, fy = np.float32(0), np.float32(0)
        for j in range(offsets[i], offsets[i + 1]):
            other = indices[j]
            dx = x0 - y[other, 0]
            dy = y0 - y[other, 1]
            inv = one / (one + dx * dx + dy * dy)
            c = weights[j] * (inv + tail * np.sqrt(inv))
            fx += c * dx
            fy += c * dy
        out[i, 0], out[i, 1] = fx, fy
    return out


class Attraction:
    """Convert a fixed graph only once; coordinates change each epoch."""
    def __init__(self, n, src, dst, weight):
        graph = csr_matrix((weight.numpy(), (src.numpy(), dst.numpy())), shape=(n, n))
        self.arrays = graph.indptr, graph.indices, graph.data

    def __call__(self, y, scale):
        return torch.from_numpy(_compute(_attraction, y.numpy(), *self.arrays)).mul_(scale)


@njit(cache=True, parallel=True, fastmath=_DISTANCE_FLAGS)
def _refine(x, graph):
    """One deterministic graph-descent pass. Input and output never alias."""
    n, k = graph.shape
    idx = np.empty_like(graph)
    dist = np.empty((n, k), dtype=np.float32)
    for i in prange(n):
        ids, d2 = idx[i], dist[i]
        # Reverse an already sorted row to form a max heap in linear time.
        for j in range(k):
            ids[j] = graph[i, k - 1 - j]
            d2[j] = _squared_distance(x[i], x[ids[j]])
        for j in graph[i]:
            for p in graph[j]:
                if p == i:
                    continue
                value = _squared_distance(x[i], x[p])
                if value < d2[0]:
                    present = False
                    for u in ids:
                        if u == p:
                            present = True
                            break
                    if not present:
                        ids[0], d2[0] = p, value
                        _sift_down(ids, d2, k)
        _sort_heap(ids, d2)
    return idx, dist


@njit(cache=True, parallel=True)
def _adam(y, grad, m, v, b1, b2, rate_m, rate_v, corr_m, corr_v, lr, cap, eps):
    """One row-wise step with the same two norm clips as the tensor update."""
    limit = np.float32(50)
    for i in prange(len(y)):
        x, z = grad[i, 0], grad[i, 1]
        r2 = x*x + z*z
        if r2 > limit*limit:
            scale = limit / np.sqrt(r2)
            x, z = x*scale, z*scale
        m[i, 0] = b1 * m[i, 0] + rate_m * x
        m[i, 1] = b1 * m[i, 1] + rate_m * z
        v[i, 0] = b2 * v[i, 0] + rate_v * (x*x)
        v[i, 1] = b2 * v[i, 1] + rate_v * (z*z)
        dx = lr * (m[i, 0]/corr_m) / (np.sqrt(v[i, 0]/corr_v) + eps)
        dz = lr * (m[i, 1]/corr_m) / (np.sqrt(v[i, 1]/corr_v) + eps)
        r2 = dx*dx + dz*dz
        if r2 > cap*cap:
            scale = cap / np.sqrt(r2)
            dx, dz = dx*scale, dz*scale
        y[i, 0] -= dx
        y[i, 1] -= dz


def adam_step(y, grad, m, v, b1, b2, t, lr, cap, eps):
    factors = (b1, b2, 1 - b1, 1 - b2, 1 - b1**t, 1 - b2**t, lr, cap, eps)
    _compute(_adam, y.numpy(), grad.numpy(), m.numpy(), v.numpy(), *map(np.float32, factors))


@njit(cache=True)
def _reduce_landmarks(y, indices, weights, mass):
    # Landmark rows fit in cache. Keep the same accumulation order for each
    # landmark as scatter_add, without expanding the positions or weights.
    z = np.zeros((len(mass), 2), dtype=np.float32)
    for i in range(len(y)):
        for t in range(indices.shape[1]):
            j = indices[i, t]
            z[j, 0] += y[i, 0] * weights[i, t]
            z[j, 1] += y[i, 1] * weights[i, t]
    for j in range(len(mass)):
        denom = max(mass[j], np.float32(1e-8))
        z[j, 0] /= denom
        z[j, 1] /= denom
    return z


@njit(cache=True, parallel=True)
def _spread_landmarks(g, indices, weights):
    out = np.empty((len(indices), 2), dtype=np.float32)
    for i in prange(len(indices)):
        u = v = np.float32(0)
        for t in range(indices.shape[1]):
            j = indices[i, t]
            u += g[j, 0] * weights[i, t]
            v += g[j, 1] * weights[i, t]
        out[i, 0], out[i, 1] = u, v
    return out


class Landmarks:
    """The fixed sparse map between landmarks and particles, in both directions."""
    def __init__(self, indices, weights, mass):
        self.args = indices.numpy(), weights.numpy()
        self.mass = mass.numpy()

    def reduce(self, y):
        return torch.from_numpy(_reduce_landmarks(y.numpy(), *self.args, self.mass))

    def spread(self, g):
        return torch.from_numpy(_compute(_spread_landmarks, g.numpy(), *self.args))


@njit(cache=True)
def _patch_centers(y, assignment, masses):
    centers = np.zeros((len(masses), 2), dtype=np.float32)
    for i in range(len(y)):
        group = assignment[i]
        centers[group, 0] += y[i, 0]
        centers[group, 1] += y[i, 1]
    for j in range(len(masses)):
        centers[j, 0] /= max(np.float32(1.), masses[j])
        centers[j, 1] /= max(np.float32(1.), masses[j])
    return centers


@njit(cache=True, parallel=True)
def _pressure_moments(y, assignment, center, att, rep):
    # Accumulating float64 moments keeps thread reductions insensitive to
    # summation order; each point's actual force is computed in float32.
    dilation = span = balance = norm = 0.0
    for i in prange(len(y)):
        j = assignment[i]
        x0 = y[i, 0] - center[j, 0]
        x1 = y[i, 1] - center[j, 1]
        gx = att[i, 0] + rep[i, 0]
        gy = att[i, 1] + rep[i, 1]
        dx = att[i, 0] - rep[i, 0]
        dy = att[i, 1] - rep[i, 1]
        length = np.sqrt(gx*gx + gy*gy)
        dilation += x0*gx + x1*gy
        span += np.sqrt(x0*x0 + x1*x1) * length
        balance += dx*gx + dy*gy
        norm += np.sqrt(dx*dx + dy*dy) * length
    return dilation / (span + 1.e-8), balance / (norm + 1.e-8)


def pressure(y, assignment, masses, heat, attraction, repulsion):
    """Projected radial work and local force balance in one pointwise pass."""
    points, groups = y.numpy(), assignment.numpy()
    means = _patch_centers(points, groups, masses.numpy())
    smooth = heat @ torch.from_numpy(means)
    return _compute(_pressure_moments, points, groups, smooth.numpy(),
                    attraction.numpy(), repulsion.numpy())


@njit(cache=True, fastmath=True)
def _macro_force(y, target, weights, inv_r2):
    out = np.empty_like(y)
    one = np.float32(1)
    soft = np.float32(0.25)
    for i in range(len(y)):
        ax = np.float32(0)
        ay = np.float32(0)
        for j in range(len(y)):
            dx = y[i, 0] - y[j, 0]
            dy = y[i, 1] - y[j, 1]
            r2 = (dx*dx + dy*dy) * inv_r2
            c = weights[i, j] * (r2 - target[i, j]) / ((r2 + soft)*(one + r2))
            ax += c*dx
            ay += c*dy
        out[i, 0] = ax * inv_r2
        out[i, 1] = ay * inv_r2
    return out


@njit(cache=True, fastmath=True)
def _pair_scale2(y, w, total, d2, vals, wts):
    """Squared distance at the weighted median over pairs at positive distance.

    ``w`` holds one weight per unordered pair (i, j < i), row by row; ``d2``, ``vals``
    and ``wts`` are scratch of the same length. A weighted histogram brackets the median
    and the pairs of the bracketing bin are sorted: the result is the exact median
    element, in three linear passes and no full sort.
    """
    n = len(y)
    k = 0
    zero = 0.0
    hi = 0.0
    for i in range(n):
        for j in range(i):
            dx = y[i, 0] - y[j, 0]
            dy = y[i, 1] - y[j, 1]
            val = dx*dx + dy*dy
            d2[k] = val
            if val > hi:
                hi = val
            elif val <= 0:
                zero += w[k]
            k += 1
    half = 0.5 * (total - zero)
    if half <= 0 or hi <= 0:
        return -1.0
    bins = 2048
    scale = bins / (hi * 1.000001)
    hist = np.zeros(bins)
    for k in range(len(d2)):
        if d2[k] > 0:
            hist[int(d2[k] * scale)] += w[k]
    b = 0
    acc = 0.0
    while b < bins - 1 and acc + hist[b] < half:
        acc += hist[b]
        b += 1
    count = 0
    for k in range(len(d2)):
        if d2[k] > 0 and int(d2[k] * scale) == b:
            vals[count] = d2[k]
            wts[count] = w[k]
            count += 1
    order = np.argsort(vals[:count])
    for k in order:
        acc += wts[k]
        if acc >= half:
            return vals[k]
    return vals[order[-1]] if count else hi


class MacroForce:
    """Cache the fixed factors of the Cauchy gradient during optimization."""
    def __init__(self, d_hat, weights):
        self.target = d_hat.numpy() ** 2
        pair = weights.numpy().astype(np.float32)
        low = np.tril_indices(len(pair), -1)
        self.pair_weight = np.ascontiguousarray(pair[low] + pair.T[low])
        self.pair_total = float(self.pair_weight.sum(dtype=np.float64))
        self.scratch = np.empty((3, len(self.pair_weight)), dtype=np.float32)
        self.weights = (4.0 / max(float(weights.sum()), 1e-12)) * weights.numpy() / (1.0 + self.target)

    def __call__(self, positions):
        y = positions.numpy()
        scale2 = float(_pair_scale2(y, self.pair_weight, self.pair_total,
                                    self.scratch[0], self.scratch[1], self.scratch[2]))
        radius = max(float(np.sqrt(scale2 + 1.e-12)), 1.e-4) if scale2 > 0 else 1.0
        grad = _macro_force(y, self.target, self.weights, np.float32(1 / radius**2))
        return torch.from_numpy(grad), radius


@njit(cache=True, parallel=True)
def _mesh_limits(y):
    """Linear 0.05th and 99.95th percentiles, using four tiny tail heaps."""
    rank = (len(y) - 1) / 2000.0
    k = int(rank) + 2
    frac = rank - int(rank)
    limits = np.empty((2, 2), dtype=np.float32)
    for t in prange(4):
        axis = t % 2
        sign = np.float32(1 if t < 2 else -1)
        heap = np.full(k, np.inf, dtype=np.float32)
        for i in range(len(y)):
            val = sign * y[i, axis]
            if val < heap[0]:
                p = 0
                while 2 * p + 1 < k:
                    child = 2 * p + 1
                    if child + 1 < k and heap[child + 1] > heap[child]:
                        child += 1
                    if val >= heap[child]:
                        break
                    heap[p] = heap[child]
                    p = child
                heap[p] = val
        # The largest two entries of a max heap are the root and its
        # larger child; these bracket the requested fractional rank.
        lower = max(heap[1], heap[2]) if k > 2 else heap[1]
        limits[t // 2, axis] = sign * ((1 - frac) * lower + frac * heap[0])
    return limits


def mesh_limits(y):
    return torch.from_numpy(_compute(_mesh_limits, y.numpy()))


@njit(inline='always')
def _weights(point, origin, inv_h, size):
    one, zero = np.float32(1), np.float32(0)
    top = np.float32(size - 1.0001)
    x, y = (point[0]-origin[0])*inv_h, (point[1]-origin[1])*inv_h
    u, v = max(zero, min(x, top)), max(zero, min(y, top))
    i, j = int(u), int(v)
    fx, fy = u - np.float32(i), v - np.float32(j)
    denom = one + ((x-u)*(x-u) + (y-v)*(y-v)) / (inv_h*inv_h)
    return i, j, (one-fx)*(one-fy), fx*(one-fy), (one-fx)*fy, fx*fy, one / denom


@njit(cache=True)
def _mass_grid(y, origin, inv_h, mass, grid):
    for p in range(len(y)):
        i, j, a, b, c, d, _ = _weights(y[p], origin, inv_h, grid.shape[0] // 2)
        m = mass[p]
        grid[i, j] += a*m
        grid[i+1, j] += b*m
        grid[i, j+1] += c*m
        grid[i+1, j+1] += d*m


@njit(cache=True, parallel=True)
def _field_at_points(y, origin, inv_h, mass, fx, fy):
    out = np.empty_like(y)
    for p in prange(len(y)):
        i, j, a, b, c, d, decay = _weights(y[p], origin, inv_h, fx.shape[0])
        scale = decay * mass[p]
        out[p, 0] = scale*(a*fx[i,j] + b*fx[i+1,j] + c*fx[i,j+1] + d*fx[i+1,j+1])
        out[p, 1] = scale*(a*fy[i,j] + b*fy[i+1,j] + c*fy[i,j+1] + d*fy[i+1,j+1])
    return out


@njit(cache=True, parallel=True)
def _kernel_quadrant(g, h, core):
    """Samples needed by one even/even and one odd/even transform."""
    potential = np.empty((g+1, g+1), dtype=np.float32)
    force = np.empty((g-1, g+1), dtype=np.float32)
    one = np.float32(1)
    for i in prange(g+1):
        x = np.float32(i) * h
        for j in range(g+1):
            y = np.float32(j) * h
            r2 = x*x + y*y
            value = one / (one + r2)
            potential[i, j] = value
            if 0 < i < g:
                force[i-1, j] = x * (value / (h*h + r2) if core else value*value)
    return potential, force


@njit(cache=True, parallel=True)
def _multiply_fields(density, potential, force):
    """Expand the two symmetries while multiplying by the density spectrum."""
    n, width = density.shape
    g = width - 1
    spectra = np.empty((2, n, width), dtype=np.complex64)
    energy = np.empty(n, dtype=np.float64)
    for i in prange(n):
        row = np.int64(i)
        r = min(row, n-row)
        sign = np.float32(1 if row <= g else -1)
        total = 0.0
        for j in range(width):
            v = density[i, j]
            power = potential[r, j] * (v.real*v.real + v.imag*v.imag)
            total += power if j == 0 or j == g else 2.0 * power
            # The odd x kernel has spectrum -i times its sine transform.
            # Its transpose supplies the y field. DC and Nyquist vanish.
            z = np.complex64(complex(v.imag, -v.real))
            spectra[0, i, j] = z * (sign * force[r-1, j]) if 0 < r < g else 0
            spectra[1, i, j] = z * force[j-1, r] if 0 < j < g else 0
        energy[i] = total
    return spectra, energy


class Mesh:
    """Stream bilinear scatter and interpolation without n-by-4 temporaries."""
    def __init__(self, y, origin, inv_h, size, mass):
        if mass is None:
            mass = y.new_ones(len(y))
        self.points = y.numpy(), origin.numpy(), np.float32(inv_h), mass.numpy()
        self.grid = y.new_zeros((2*size, 2*size))
        _mass_grid(*self.points, self.grid.numpy())

    def repulsion(self, h, core, beta):
        """Return the linear convolution on the unpadded square only.

        Differences of two occupied cells never reach ±g. The force can
        therefore be extended as an odd function with zero at g; DCT-I
        and DST-I give the same spectra as an explicit 2g periodic grid.
        Parseval gives the partition sum without a third inverse FFT.
        """
        from scipy import fft

        g = len(self.grid) // 2
        workers = min(torch.get_num_threads(), get_num_threads())
        potential, force = _compute(_kernel_quadrant, g, np.float32(h), core)
        potential = fft.dctn(potential, type=1, workers=workers, overwrite_x=True)
        force = fft.dct(force, type=1, axis=1, workers=workers, overwrite_x=True)
        force = fft.dst(force, type=1, axis=0, workers=workers, overwrite_x=True)
        density = torch.fft.rfft2(self.grid).numpy()
        spectra, energy = _compute(_multiply_fields, density, potential, force)
        total = max(float(energy.sum() / self.grid.numel()), 1e-6)
        fields = fft.ifft(spectra, axis=1, workers=workers, overwrite_x=True)[:, :g]
        fx, fy = fft.irfft(fields, axis=2, workers=workers, overwrite_x=True)[:, :, :g]
        force = _compute(_field_at_points, *self.points, fx, fy)
        return torch.from_numpy(force).mul_(-4 * beta / total), total

    def gather(self, potential, fx, fy, beta):
        # Scatter and interpolation are transposes, so sum_i m_i * phi_i
        # equals the dot product of the mass and potential grids.
        g = len(potential)
        total = max(float((self.grid[:g, :g] * potential).sum()), 1e-6)
        force = _compute(_field_at_points, *self.points, fx.numpy(), fy.numpy())
        return torch.from_numpy(force).mul_(-4 * beta / total), total
