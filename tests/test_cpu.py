"""Numerical contracts for the accelerated CPU graph and force."""
import numpy as np
import pytest
import torch
from scipy.spatial.distance import cdist

from meridian._cpu import Attraction, ivf_knn
from meridian.primitives import density_tempered_seeding, symmetrize_knn_edges


@pytest.mark.parametrize('features', [11, 50, 97])
def test_cpu_graph_exact_with_all_cells_and_when_probes_are_sparse(features):
    rng = np.random.default_rng(7)
    x = torch.from_numpy(rng.normal(size=(153, features)).astype('f'))
    centers = x[::4]
    assign = torch.arange(len(x)) % len(centers)
    other = x[:8] + 0.3
    for q, remove_self in [(x, True), (other, False)]:
        d = cdist(q, x)
        if remove_self:
            np.fill_diagonal(d, np.inf)
        for probes in (1, len(centers)):
            # A single list has at most 4 points, less than the requested 9.
            idx, got = ivf_knn(x, centers, assign, q, 9, probes, remove_self)
            np.testing.assert_allclose(got.numpy(), np.sort(d, axis=1)[:, :9], rtol=2e-6)
            np.testing.assert_allclose(got.numpy(), np.take_along_axis(d, idx.numpy(), 1), rtol=2e-6)


def test_cpu_graph_returns_distinct_neighbors_not_self_or_duplicates():
    rng = np.random.default_rng(51)
    x = torch.from_numpy(np.repeat(rng.normal(size=(100, 16)).astype('f'), 3, axis=0))
    c, a, _ = density_tempered_seeding(x, n_landmarks=23, seed=27)
    idx, d = ivf_knn(x, c, a, x, 9, 3, True)
    assert not torch.any(idx == torch.arange(len(x))[:, None])
    assert (idx.sort().values.diff() > 0).all()
    assert (d.diff() >= 0).all()
    assert (d[:, :2] == 0).all()


def test_compiled_sparse_attraction_matches_tensor_scatter():
    gen = torch.Generator().manual_seed(94)
    y = torch.randn((50, 2), generator=gen)
    neigh = torch.cdist(y, y).argsort()[:, 1:9]
    src, dst, w = symmetrize_knn_edges(neigh, torch.rand(neigh.shape, generator=gen))
    delta = y[src] - y[dst]
    inv = 1 / (1 + delta.square().sum(1))
    ref = torch.zeros_like(y)
    ref.index_add_(0, src, (2.5 * w * (inv + 0.01 * inv.sqrt()))[:, None] * delta)
    torch.testing.assert_close(Attraction(len(y), src, dst, w)(y, 2.5), ref, rtol=2e-5, atol=2e-6)


def test_macro_force_matches_tensor_gradient_and_median_scale():
    from meridian._cpu import MacroForce
    from meridian.meridian import _macro_cauchy_grad

    gen = torch.Generator().manual_seed(55)
    for count in (11, 80, 151):
        z = torch.randn((count, 2), generator=gen)
        target = torch.cdist(torch.randn((count, 12), generator=gen),
                             torch.randn((count, 12), generator=gen))
        weight = torch.rand((count, count), generator=gen)
        expected, radius = _macro_cauchy_grad(z, target, weight)
        got, scale = MacroForce(target, weight)(z)
        np.testing.assert_allclose(radius, scale, rtol=2e-6)
        torch.testing.assert_close(got, expected, rtol=1e-4, atol=2e-6)


def test_mass_weighted_mesh_interpolates_affine_fields_and_damps_outliers():
    from meridian._cpu import Mesh

    gen = torch.Generator().manual_seed(792)
    origin = torch.tensor([-6.0, 2.0])
    pos = torch.rand(110, 2, generator=gen) * 8 - 0.5
    y = origin + pos / 2
    mass = 0.3 + torch.rand(len(y), generator=gen)
    grid = Mesh(y, origin, 2.0, 8, mass)
    torch.testing.assert_close(grid.grid.sum(), mass.sum())
    i, j = torch.meshgrid(torch.arange(8.), torch.arange(8.), indexing='ij')
    force, total = grid.gather(i + 2*j + 1, i - j, 3*i + 2*j, beta=0.25)
    uv = pos.clamp(0, 7 - 1.e-4)
    u, v = uv.T
    ref_total = (mass * (u + 2*v + 1)).sum()
    expected = torch.stack([u - v, 3*u + 2*v], 1)
    attenuation = 1 / (1 + ((uv - pos) / 2).square().sum(1))
    torch.testing.assert_close(torch.tensor(total), ref_total)
    torch.testing.assert_close(force, -expected * (mass * attenuation / ref_total)[:, None])


def test_sequential_sampling_rejects_stale_proposals_and_depletes_support():
    from meridian._cpu import _accept_centers, draw_centers

    x = np.array([0, 1, 1.2, 5, 5.1], dtype='f')[:, None]
    # Initially only 0 is selected. After admitting 1, the repeated 1 has
    # zero weight and 1.2 has only 1/6 of its original weight. After 5, the
    # last proposal retains 0.1/5.1 of its weight, above its uniform draw.
    got = _accept_centers(x, x[:, 0]**2, np.array([1, 1, 2, 3, 4]),
                          np.array([0, .5, .3, .25, .01]), .5)
    np.testing.assert_array_equal(got, [1, 3, 4])
    points = torch.from_numpy(x.repeat(7, axis=0))
    for alpha in (.2, .5, 2.):
        def draw():
            return draw_centers(points, 0, 16, alpha, torch.Generator().manual_seed(35))
        chosen = draw()
        np.testing.assert_array_equal(chosen, draw())
        np.testing.assert_array_equal(torch.unique(points[chosen[:5]]), x[:, 0])
        assert np.all((0 <= chosen) & (chosen < len(points)))


def test_grid_bounds_match_linear_order_statistics_on_both_axes():
    from meridian._cpu import mesh_limits

    rng = np.random.default_rng(42)
    for n in (2001, 3333, 4001, 70000):
        y = rng.normal(size=(n, 2)).astype('f')
        y[:, 1] = np.sort(y[:, 1])[::-1]
        y[:7, 0] = 100
        expected = np.quantile(y, [.0005, .9995], axis=0)
        np.testing.assert_allclose(mesh_limits(torch.from_numpy(y)), expected, rtol=1e-6)


def test_live_landmark_map_and_its_adjoint_match_dense_products():
    from meridian._cpu import Landmarks

    gen = torch.Generator().manual_seed(10)
    idx = torch.randint(16, (80, 4), generator=gen)
    weights = torch.rand((80, 4), generator=gen)
    dense = torch.zeros(80, 17).scatter_add_(1, idx, weights)  # last column empty
    mass = dense.sum(0)
    op = Landmarks(idx, weights, mass)
    y = torch.randn((80, 2), generator=gen)
    g = torch.randn((17, 2), generator=gen)
    torch.testing.assert_close(op.reduce(y), (dense.T @ y) / mass[:, None].clamp_min(1.e-8))
    torch.testing.assert_close(op.spread(g), dense @ g)


def test_cpu_adam_matches_tensor_update_with_both_norm_clips():
    from meridian._cpu import adam_step

    gen = torch.Generator().manual_seed(71)
    y = torch.randn((50, 2), generator=gen)
    m, v = torch.zeros_like(y), torch.zeros_like(y)
    ref, mr, vr = y.clone(), m.clone(), v.clone()
    for t, cap in enumerate((.05, .25, .1), 1):
        grad = torch.randn(y.shape, generator=gen) * torch.linspace(0, 200, len(y))[:, None]
        g = grad * (50 / torch.linalg.vector_norm(grad, dim=1, keepdim=True).clamp_min(50))
        mr = .85 * mr + .15 * g
        vr = .99 * vr + .01 * g.square()
        step = .15 * (mr / (1 - .85**t)) / ((vr / (1 - .99**t)).sqrt() + 1e-8)
        ref -= step * (cap / torch.linalg.vector_norm(step, dim=1, keepdim=True).clamp_min(cap))
        adam_step(y, grad, m, v, .85, .99, t, .15, cap, 1e-8)
        torch.testing.assert_close(y, ref)
        torch.testing.assert_close(m, mr)
        torch.testing.assert_close(v, vr)


def test_macro_force_cannot_translate_or_dilate_unequal_populations():
    from meridian.meridian import _project_macro

    gen = torch.Generator().manual_seed(190)
    y = torch.randn((200, 2), generator=gen, dtype=torch.float64)
    weights = torch.rand((200, 5), generator=gen, dtype=y.dtype)
    weights[:, -2] *= .01  # a rare patch and a completely empty patch
    weights[:, -1] = 0
    weights /= weights.sum(1, keepdim=True)
    mass = weights.sum(0)[:, None]
    z = (weights.T @ y) / mass.clamp_min(1.e-8)
    raw = torch.randn(z.shape, generator=gen, dtype=y.dtype)
    force = raw * (len(y) / mass.clamp_min(1)).clamp_max(5. * len(y) / len(z))
    share = mass / mass.sum()
    projected = _project_macro(z, force, share)
    spread = weights @ projected
    torch.testing.assert_close(spread.mean(0), torch.zeros(2, dtype=y.dtype))
    assert (spread * (y - y.mean(0))).sum().abs() < 1.e-10
    assert spread.norm() > 0
    torch.testing.assert_close(_project_macro(z, projected, share), projected)
    torch.testing.assert_close(_project_macro(z + 2., force + 4., share), projected)


def test_symmetric_convolution_and_energy_equal_explicit_padded_mesh():
    from meridian.primitives import fft_cauchy_repulsion_2d

    gen = torch.Generator().manual_seed(733)
    y = torch.randn((4901, 2), generator=gen)
    y[42] *= 100  # outlier attenuation is applied after interpolation
    weights = .1 + torch.rand(len(y), generator=gen)
    for side in (7, 64, 125, 256, 512):
        for core, mass in ((True, weights), (False, None)):
            kwargs = dict(grid_size=side, beta_rep=.27, mass_pt=mass, core=core)
            ref, energy, _ = fft_cauchy_repulsion_2d(y, **kwargs, return_grid=True)
            got, total = fft_cauchy_repulsion_2d(y, **kwargs)
            np.testing.assert_allclose(total, energy, rtol=2.e-6)
            assert torch.norm(got-ref) < 3.e-6 * torch.norm(ref)


def test_step_sized_mesh_matches_explicit_grid_and_preserves_frozen_state():
    from meridian.primitives import fft_cauchy_repulsion_2d

    gen = torch.Generator().manual_seed(73)
    y = torch.rand((1000, 2), generator=gen)
    y[0], y[1] = 0, 1  # padded span = 1.18
    for step, size in [(.05, 16), (.02, 32), (.01, 64), (.001, 256), (0., 256)]:
        ref, energy = fft_cauchy_repulsion_2d(y, grid_size=size, core=True)
        force, total = fft_cauchy_repulsion_2d(y, grid_size=256, step_size=step, core=True)
        torch.testing.assert_close(force, ref)
        assert total == energy
    _, _, frozen = fft_cauchy_repulsion_2d(y, grid_size=256, step_size=.5, return_grid=True)
    assert frozen['G'] == 256
    np.testing.assert_allclose(frozen['h'], 1.18 / 255, rtol=2.e-6)


def test_compiled_pressure_matches_both_tensor_moments():
    from meridian._cpu import pressure

    gen = torch.Generator().manual_seed(31)
    y = torch.randn((611, 2), generator=gen)
    ids = torch.randint(18, (len(y),), generator=gen)
    mass = torch.bincount(ids, minlength=20).float().clamp_min(1)
    heat = torch.randn((len(mass), len(mass)), generator=gen).softmax(1)
    means = torch.zeros(len(mass), 2).index_add_(0, ids, y) / mass[:, None]
    relative = y - (heat @ means)[ids]
    att = torch.randn(y.shape, generator=gen)
    for rep in (torch.randn(y.shape, generator=gen), -att, att, -att * .5):
        local = att + rep
        expected = [float((u * local).sum()) / (float((u.norm(dim=1) * local.norm(dim=1)).sum()) + 1.e-8)
                    for u in (relative, att - rep)]
        np.testing.assert_allclose(pressure(y, ids, mass, heat, att, rep), expected, atol=2.e-6)


def test_mesh3d_matches_explicit_padded_fft():
    from meridian._nd import fft_cauchy_repulsion_3d

    gen = torch.Generator().manual_seed(733)
    y = torch.randn((2400, 3), generator=gen)
    y[42] *= 80.0
    weights = 0.1 + torch.rand(len(y), generator=gen)
    for side in (12, 24, 32):
        for core, mass in ((True, weights), (False, None)):
            ref, z_ref, _ = fft_cauchy_repulsion_3d(
                y, grid_size=side, beta_rep=0.27, mass_pt=mass, core=core, return_grid=True
            )
            got, z_got = fft_cauchy_repulsion_3d(
                y, grid_size=side, beta_rep=0.27, mass_pt=mass, core=core, return_grid=False
            )
            np.testing.assert_allclose(z_got, z_ref, rtol=3e-6)
            assert torch.norm(got - ref) < 5e-6 * torch.norm(ref)


def test_compiled_3d_cpu_kernels_match_tensor_references():
    from meridian._cpu import Attraction, Landmarks, MacroForce, adam_step, pressure, mesh_limits_3d
    from meridian.meridian import _macro_cauchy_grad

    gen = torch.Generator().manual_seed(911)
    y = torch.randn((120, 3), generator=gen)

    # mesh_limits_3d
    y_big = torch.randn((3001, 3), generator=gen)
    np.testing.assert_allclose(
        mesh_limits_3d(y_big).numpy(),
        np.quantile(y_big.numpy(), [0.0005, 0.9995], axis=0),
        rtol=1e-5,
    )

    # Attraction 3D + fused P3M
    neigh = torch.cdist(y, y).argsort()[:, 1:9]
    src, dst, w = symmetrize_knn_edges(neigh, torch.rand(neigh.shape, generator=gen))
    att = Attraction(len(y), src, dst, w)
    delta = y[src] - y[dst]
    r2 = delta.square().sum(1)
    inv = 1.0 / (1.0 + r2)
    sq = inv.sqrt()
    ref_a = torch.zeros_like(y).index_add_(0, src, (2.5 * w * (inv + 0.01 * sq))[:, None] * delta)
    torch.testing.assert_close(att(y, 2.5), ref_a, rtol=2e-5, atol=2e-6)
    mass = 0.5 + torch.rand(len(y), generator=gen)
    h, eps_s = 0.4, 0.16
    k_sub = sq * ((eps_s * eps_s + r2).pow(-1.5) - (h * h + r2).pow(-1.5)) * (mass[src] * mass[dst])
    ref_p3m = torch.zeros_like(y).index_add_(0, src, (-1.7 * k_sub)[:, None] * delta)
    got_a, got_p3m = att.with_p3m_3d(y, 2.5, -1.7, h, eps_s, mass)
    torch.testing.assert_close(got_a, ref_a, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(got_p3m, ref_p3m, rtol=2e-5, atol=2e-5)

    # MacroForce 3D
    z = torch.randn((60, 3), generator=gen)
    tgt = torch.cdist(torch.randn((60, 8), generator=gen), torch.randn((60, 8), generator=gen))
    wt = torch.rand((60, 60), generator=gen)
    exp_g, exp_r = _macro_cauchy_grad(z, tgt, wt)
    got_g, got_r = MacroForce(tgt, wt)(z)
    np.testing.assert_allclose(got_r, exp_r, rtol=2e-6)
    torch.testing.assert_close(got_g, exp_g, rtol=1e-4, atol=2e-6)

    # Landmarks 3D
    idx_l = torch.randint(12, (80, 4), generator=gen)
    wl = torch.rand((80, 4), generator=gen)
    dense = torch.zeros(80, 13).scatter_add_(1, idx_l, wl)
    mass_l = dense.sum(0)
    lm = Landmarks(idx_l, wl, mass_l)
    y80 = torch.randn((80, 3), generator=gen)
    g13 = torch.randn((13, 3), generator=gen)
    torch.testing.assert_close(lm.reduce(y80), (dense.T @ y80) / mass_l[:, None].clamp_min(1e-8))
    torch.testing.assert_close(lm.spread(g13), dense @ g13)

    # adam_step 3D
    ya = torch.randn((50, 3), generator=gen)
    m0, v0 = torch.zeros_like(ya), torch.zeros_like(ya)
    yr, mr, vr = ya.clone(), m0.clone(), v0.clone()
    grad = torch.randn(ya.shape, generator=gen) * 70.0
    g_c = grad * (50.0 / torch.linalg.vector_norm(grad, dim=1, keepdim=True).clamp_min(50.0))
    mr = 0.85 * mr + 0.15 * g_c
    vr = 0.99 * vr + 0.01 * g_c.square()
    st = 0.15 * (mr / 0.15) / ((vr / 0.01).sqrt() + 1e-8)
    yr -= st * (0.1 / torch.linalg.vector_norm(st, dim=1, keepdim=True).clamp_min(0.1))
    adam_step(ya, grad, m0, v0, 0.85, 0.99, 1, 0.15, 0.1, 1e-8)
    torch.testing.assert_close(ya, yr, rtol=1e-5, atol=1e-6)

    # pressure 3D
    ids_p = torch.randint(12, (120,), generator=gen)
    mp = torch.bincount(ids_p, minlength=14).float().clamp_min(1.0)
    hp = torch.randn((14, 14), generator=gen).softmax(1)
    att_p = torch.randn((120, 3), generator=gen)
    rep_p = torch.randn((120, 3), generator=gen)
    means_p = torch.zeros(14, 3).index_add_(0, ids_p, y) / mp[:, None]
    rel_p = y - (hp @ means_p)[ids_p]
    loc_p = att_p + rep_p
    exp_p = [
        float((u * loc_p).sum()) / (float((u.norm(dim=1) * loc_p.norm(dim=1)).sum()) + 1e-8)
        for u in (rel_p, att_p - rep_p)
    ]
    np.testing.assert_allclose(pressure(y, ids_p, mp, hp, att_p, rep_p), exp_p, atol=2e-6)


@pytest.mark.parametrize("dim", [2, 3])
def test_optimize_cpu_charts_matches_pytorch_reference(dim):
    from meridian._charts import _graph, _optimize
    from meridian._cpu import optimize_cpu_charts

    gen = torch.Generator().manual_seed(42 + dim)
    x = torch.randn(2, 256, 16, generator=gen)
    y = x[:, :, :dim].contiguous()
    y -= y.mean(1, keepdim=True)
    idx, w = _graph(x, 15)
    expected = _optimize(y, idx, w, 4)
    got = optimize_cpu_charts(y.clone(), idx, w, 4)
    assert float(torch.abs(got - expected).mean()) < 1e-5
