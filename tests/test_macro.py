"""Macro target: rank order, scale invariance, bounds, and the compression control."""
import numpy as np
import pytest
import torch

from meridian import MERIDIAN
from meridian._macro import macro_target, pair_scale, weighted_median


def _patches(count=60, dim=12, seed=0):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn((count, dim), generator=gen) * (1.0 + 4.0 * torch.rand((count, 1), generator=gen))
    mass = 0.2 + 5.0 * torch.rand(count, generator=gen)
    return torch.cdist(x, x).fill_diagonal_(0.0), mass


def _pairs(matrix):
    i, j = torch.triu_indices(len(matrix), len(matrix), 1)
    return matrix[i, j]


@pytest.mark.parametrize("blend,exponent", [(1.0, 1.0), (0.7, 1.0), (1.0, 0.6)])
def test_target_never_reverses_the_order_of_two_distances(blend, exponent):
    D, mass = _patches()
    target = macro_target(D, mass, 1.3, blend, exponent)
    d, t = _pairs(D), _pairs(target)
    order = torch.argsort(d, stable=True)
    steps = t[order][1:] - t[order][:-1]
    assert float(steps.min()) >= -1e-5
    torch.testing.assert_close(target, target.T)
    assert float(torch.diagonal(target).abs().max()) == 0.0


def test_target_ignores_the_unit_of_distance_and_of_mass():
    D, mass = _patches(seed=3)
    base = macro_target(D, mass, 1.3, 1.0)
    torch.testing.assert_close(macro_target(37.0 * D, mass, 1.3, 1.0), base, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(macro_target(D, 0.01 * mass, 1.3, 1.0), base, rtol=1e-4, atol=1e-5)


def test_calibration_stays_between_plain_and_contrast_raised_distance():
    D, mass = _patches(seed=5)
    W = mass[:, None] * mass[None, :]
    W = W - torch.diag(torch.diagonal(W))
    x = D / pair_scale(D, W)
    target = macro_target(D, mass, 1.3, 1.0)
    low, high = torch.minimum(x, x ** 1.3), torch.maximum(x, x ** 1.3)
    assert bool((target >= low - 1e-5).all()) and bool((target <= high + 1e-5).all())
    # A surface keeps its contrast-free distances exactly.
    torch.testing.assert_close(macro_target(D, mass, 1.0, 0.0), x)


def test_weighted_median_follows_the_weight_not_the_count():
    values = torch.tensor([1.0, 2.0, 3.0, 10.0])
    assert float(weighted_median(values, torch.tensor([1.0, 1.0, 1.0, 1.0]))) == 2.0
    assert float(weighted_median(values, torch.tensor([1.0, 1.0, 1.0, 9.0]))) == 10.0
    assert float(weighted_median(values[[3, 0, 2, 1]], torch.tensor([9.0, 1.0, 1.0, 1.0]))) == 10.0


def _hub_and_satellites(seed=0):
    """A broad dense population surrounded by many small, distant ones."""
    rng = np.random.default_rng(seed)
    hub = rng.normal(size=(2400, 12)) * 1.0
    dirs = rng.normal(size=(16, 12))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    far = [9.0 * d + 0.25 * rng.normal(size=(60, 12)) for d in dirs]
    X = np.concatenate([hub] + far).astype(np.float32)
    return X, np.r_[np.ones(len(hub), bool), np.zeros(16 * 60, bool)]


def test_compression_gives_a_crowded_hub_more_of_the_frame():
    X, is_hub = _hub_and_satellites()

    def hub_share(compression):
        Y = MERIDIAN(device="cpu", seed=1, n_epochs=120, compression=compression).fit_transform(X)
        frame = (Y.max(0) - Y.min(0)).max()
        span = np.quantile(Y[is_hub], 0.95, axis=0) - np.quantile(Y[is_hub], 0.05, axis=0)
        return float(span.max() / frame)

    plain, opened = hub_share(0.0), hub_share(0.5)
    assert opened > 1.15 * plain


def test_compression_is_validated_and_absent_from_old_models_means_off():
    with pytest.raises(ValueError):
        MERIDIAN(compression=1.0)
    with pytest.raises(ValueError):
        MERIDIAN(compression=-0.1)
    X, _ = _hub_and_satellites(seed=2)
    model = MERIDIAN(device="cpu", seed=3, n_epochs=40)
    reference = model.fit_transform(X[::4])
    del model.compression            # a model pickled before the control existed
    np.testing.assert_allclose(model.fit_transform(X[::4]), reference, rtol=1e-5, atol=1e-5)
