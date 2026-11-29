"""Checks that the implementation obeys the theory of the algorithms.

Run from the repository root:  python -m pytest -q
A small 64 x 64 phantom keeps the whole suite under a minute.
"""

import numpy as np
import pytest

import spect_recon as sr
from spect_recon.projection import back_project, forward_project
from spect_recon.reconstruction import mrp_penalty

THETA = np.arange(0, 180, 3)          # 60 angles
N = 64


@pytest.fixture(scope="module")
def data():
    image = sr.make_shepplogan(N)
    measured, _ = sr.simulate_measurement(image, int(1e6), theta=THETA, seed=0)
    return image, measured


def test_backprojector_is_adjoint_up_to_a_constant():
    """<A x, y> / <x, A^T y> must be the same constant for any x, y,
    so that the constant cancels in A^T[g / A f] / A^T 1."""
    rng = np.random.default_rng(0)
    ratios = []
    for _ in range(3):
        x = rng.random((N, N))
        y = rng.random(forward_project(x, THETA).shape)
        ratios.append(np.vdot(forward_project(x, THETA), y) / np.vdot(x, back_project(y, THETA)))
    assert np.ptp(ratios) / np.mean(ratios) < 1e-3


def test_poisson_noise_is_unbiased():
    image = sr.make_shepplogan(N)
    ideal = forward_project(image, THETA)
    mean = np.mean([sr.simulate_measurement(image, int(1e6), theta=THETA, seed=s)[0] for s in range(20)], axis=0)
    assert abs(mean.sum() / ideal.sum() - 1) < 1e-3


def test_mlem_loglikelihood_increases_monotonically(data):
    image, g = data
    r = sr.mlem(g, THETA, niter=15, reference=image, track_loglike=True)
    assert np.all(np.diff(r.loglike) > 0)


def test_mlem_preserves_counts_and_positivity(data):
    image, g = data
    r = sr.mlem(g, THETA, niter=10)
    assert r.image.min() > 0
    assert abs(forward_project(r.image, THETA).sum() / g.sum() - 1) < 1e-2


def test_map_mrp_with_beta_zero_is_mlem(data):
    image, g = data
    a = sr.mlem(g, THETA, niter=5)
    b = sr.map_mrp(g, THETA, niter=5, beta=0.0)
    np.testing.assert_array_equal(a.image, b.image)


def test_osem_with_one_subset_is_mlem_and_map_mrp(data):
    image, g = data
    np.testing.assert_allclose(sr.osem_mrp(g, THETA, niter=4, n_subsets=1, beta=0).image,
                               sr.mlem(g, THETA, niter=4).image, rtol=1e-5)
    np.testing.assert_allclose(sr.osem_mrp(g, THETA, niter=4, n_subsets=1, beta=0.5).image,
                               sr.map_mrp(g, THETA, niter=4, beta=0.5).image, rtol=1e-5)


def test_subsets_partition_all_angles():
    subsets = sr.make_subsets(180, 7)
    assert sorted(np.concatenate(subsets).tolist()) == list(range(180))


def test_mrp_penalty_positive_for_beta_up_to_one():
    """1 + beta (x - M) / M >= 1 - beta > 0 for x >= 0 and beta < 1."""
    rng = np.random.default_rng(1)
    x = rng.random((N, N)) ** 4 + 1e-6          # many pixels far below their median
    for beta in (0.2, 0.6, 0.99):
        assert mrp_penalty(x, beta).min() > 0.0099
    assert (mrp_penalty(x, 3.0) <= 1e-6).any()   # beta > 1 can make it non-positive


def test_mrp_leaves_locally_monotonic_images_unchanged():
    """A median-root (e.g. a linear ramp) is a fixed point of the prior: penalty == 1."""
    ramp = np.tile(np.linspace(0.1, 1.0, N), (N, 1))
    p = mrp_penalty(ramp, beta=0.8, window=5)
    np.testing.assert_allclose(p[:, 3:-3], 1.0, atol=1e-5)
