"""Image quality metrics and profiles (docs/algorithms.md §8, thesis section 1.4)."""

import numpy as np
from scipy.ndimage import map_coordinates
from skimage.metrics import structural_similarity


def rmse(reference, image):
    """[Eq. RMSE] sqrt(mean((x - y)^2)) (thesis eq. 11)."""
    return float(np.sqrt(np.mean((reference - image) ** 2)))


def ssim(reference, image):
    """[Eq. SSIM] scikit-image implementation, data_range = range of the reference (thesis eq. 12)."""
    return float(structural_similarity(reference, image,
                                       data_range=float(reference.max() - reference.min())))


def poisson_loglike(measured, projection):
    """[Eq. LOGLIKE] sum_i [g_i ln(gbar_i) - gbar_i], without the constant ln(g_i!) term
    (docs §4, thesis eq. 17)."""
    mask = projection > 0
    return float((measured[mask] * np.log(projection[mask]) - projection[mask]).sum())


def normalize_minmax(values):
    """Scale a profile to [0, 1] using its own minimum and maximum."""
    return (values - values.min()) / (values.max() - values.min() + 1e-12)


def line_profile(image, row=None, half_width=0, normalize=True):
    """Horizontal profile, averaged over ``2 * half_width + 1`` rows."""
    row = image.shape[0] // 2 if row is None else row
    p = image[row - half_width:row + half_width + 1, :].mean(axis=0)
    return normalize_minmax(p) if normalize else p


def circle_coordinates(shape, radius_px, n_points=720, center=None):
    """Points (x, y, angle) on a circle; the centre defaults to the image centre."""
    cy, cx = ((shape[0] - 1) / 2, (shape[1] - 1) / 2) if center is None else center
    angle = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    return cx + radius_px * np.cos(angle), cy + radius_px * np.sin(angle), angle


def circular_profile(image, radius_px, n_points=720, center=None, normalize=True):
    """Profile along a circle (used for the ring of NEMA spheres).

    Returns ``(angle_deg, profile)``.
    """
    x, y, angle = circle_coordinates(image.shape, radius_px, n_points, center)
    p = map_coordinates(image, [y, x], order=1, mode="constant")
    return np.degrees(angle), (normalize_minmax(p) if normalize else p)


def nema_ring_radius_px(image):
    """Radius (pixels) of the circle through the NEMA sphere centres."""
    from .phantoms import NEMA_SIZE_MM, NEMA_SPHERE_RING_RADIUS_MM
    return NEMA_SPHERE_RING_RADIUS_MM / NEMA_SIZE_MM * image.shape[0]
