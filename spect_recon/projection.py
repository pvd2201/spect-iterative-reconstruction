"""Projection model and Poisson noise (docs/algorithms.md §1-2, thesis sections 1.2, 2.4.2-2.4.3).

The system matrix A is never built explicitly:
    A x      -> Radon transform              (forward_project)
    A^T y    -> unfiltered back projection   (back_project)
    A^T 1    -> sensitivity map              (sensitivity_map)
"""

import numpy as np
from skimage.transform import radon, iradon

THETA = np.arange(0, 180, 1)   # 180 projection angles, 0..179 degrees


def forward_project(image, theta=THETA):
    """[Eq. RADON] A f: line integrals of the image (docs §1, thesis eq. 9-10)."""
    return radon(image, theta, circle=False)


def back_project(sinogram, theta=THETA):
    """[Eq. BACKPROJ] A^T y: unfiltered back projection (docs §1).

    ``filter_name=None`` means no filtering, so this is a pure back projection,
    not a reconstruction. It equals A^T up to a constant factor (360/pi for
    180 angles), which cancels in MLEM/OSEM; see tests/test_principles.py.
    """
    return iradon(sinogram, theta, filter_name=None, circle=False)


def sensitivity_map(sinogram_shape, theta=THETA, eps=1e-6):
    """[Eq. SENS] s_j = sum_i a_ij = (A^T 1)_j, clipped at ``eps`` (docs §1, thesis eq. 7-8)."""
    return np.maximum(back_project(np.ones(sinogram_shape, dtype=np.float32), theta), eps)


def simulate_measurement(image, counts, theta=THETA, seed=None):
    """[Eq. POISSON] Noisy sinogram with ``counts`` expected photons in total
    (docs §2, thesis eq. 43).

    1. Ideal sinogram from the Radon transform.
    2. Normalize it into a probability map (sum = 1) and multiply by ``counts``.
    3. Draw a Poisson sample independently in each bin.
    4. Rescale back to the intensity scale of the ideal sinogram.

    Returns ``(measured, ideal_sinogram)``.
    """
    rng = np.random.default_rng(seed)
    sinogram = forward_project(image, theta)                             # 1. p = R f
    total = sinogram.sum()
    measured = rng.poisson(sinogram / total * counts).astype(np.float32)  # 2-3. g_i ~ Poisson(counts · p_i / Σp)
    measured *= total / counts                                           # 4. back to the intensity scale
    return measured, sinogram
