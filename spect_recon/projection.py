"""Projection model and Poisson noise (thesis sections 1.2.4-1.2.5, 2.4.2-2.4.3).

The system matrix A is never built explicitly:
    A x      -> Radon transform              (forward_project)
    A^T y    -> unfiltered back projection   (back_project)
    A^T 1    -> sensitivity map              (sensitivity_map)
"""

import numpy as np
from skimage.transform import radon, iradon

THETA = np.arange(0, 180, 1)   # 180 projection angles, 0..179 degrees


def forward_project(image, theta=THETA):
    return radon(image, theta, circle=False)


def back_project(sinogram, theta=THETA):
    return iradon(sinogram, theta, filter_name=None, circle=False)


def sensitivity_map(sinogram_shape, theta=THETA, eps=1e-6):
    """Back projection of a sinogram of ones (A^T 1), clipped at ``eps``."""
    return np.maximum(back_project(np.ones(sinogram_shape, dtype=np.float32), theta), eps)


def simulate_measurement(image, counts, theta=THETA, seed=None):
    """Noisy sinogram with ``counts`` expected photons in total.

    1. Ideal sinogram from the Radon transform.
    2. Normalize it into a probability map (sum = 1) and multiply by ``counts``.
    3. Draw a Poisson sample independently in each bin.
    4. Rescale back to the intensity scale of the ideal sinogram.

    Returns ``(measured, ideal_sinogram)``.
    """
    rng = np.random.default_rng(seed)
    sinogram = forward_project(image, theta)
    total = sinogram.sum()
    measured = rng.poisson(sinogram / total * counts).astype(np.float32)
    measured *= total / counts
    return measured, sinogram
