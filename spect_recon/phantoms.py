"""Digital phantoms (thesis section 2.4.1).

All phantoms are 300 x 300 pixels with intensities normalized to [0, 1]
(relative activity) and are stored as 8-bit PNG files in ``data/``.
"""

from pathlib import Path

import numpy as np
from PIL import Image
from skimage import io
from skimage.data import shepp_logan_phantom
from skimage.transform import resize

from .paths import DATA_DIR, PHANTOM_FILES

# ----------------------------------------------------------------------------
# NEMA NU 1-2018 geometry (mm). Relative activity: hot 8 : background 1 : cold 0
# ----------------------------------------------------------------------------
NEMA_SIZE_MM = 300.0
NEMA_BACKGROUND = 0.125
NEMA_HOT = 1.0
NEMA_COLD = 0.0
NEMA_SPHERE_RING_RADIUS_MM = 57.2   # distance from the lung insert centre to each sphere centre
NEMA_SPHERES = [                    # (name, inner diameter mm, angle deg, activity)
    ("17 mm Hot", 17.0, 120.0, NEMA_HOT),
    ("13 mm Hot", 13.0, 60.0, NEMA_HOT),
    ("22 mm Hot", 22.0, 180.0, NEMA_HOT),
    ("37 mm Cold", 37.0, 0.0, NEMA_COLD),
    ("28 mm Hot", 28.0, 240.0, NEMA_HOT),
    ("28 mm Cold", 28.0, 300.0, NEMA_COLD),
]


def _resize(img, n):
    return resize(img, (n, n), order=1, mode="constant", cval=0,
                  anti_aliasing=True, preserve_range=True)


def make_nema(n=300, size_mm=NEMA_SIZE_MM, res_mm=0.1):
    """2D cross-section of the NEMA NU 1-2018 body phantom.

    The phantom is drawn on a fine grid (``res_mm`` per pixel) and then
    downsampled to ``n x n`` with linear interpolation and anti-aliasing.
    The geometry is shifted by 35 mm so that the lung insert (and therefore
    the ring of spheres) is centred in the image.
    """
    m = int(size_mm / res_mm)
    x = (np.arange(m) - m / 2) * res_mm
    X, Y = np.meshgrid(x, x)
    Y = Y + 35.0

    phantom = np.zeros((m, m), dtype=np.float32)

    # Body: one large circle (top) and two smaller circles (bottom corners)
    r_top, r_bottom, x_side, wall = 147.0, 77.0, 70.0, 3.0

    def body(extra):
        top = X**2 + Y**2 <= (r_top + extra) ** 2
        left = (X + x_side) ** 2 + Y**2 <= (r_bottom + extra) ** 2
        right = (X - x_side) ** 2 + Y**2 <= (r_bottom + extra) ** 2
        mask = (top & (Y >= 0)) | (left & (Y < 0)) | (right & (Y < 0))
        mask |= (X >= -x_side - extra) & (X <= x_side + extra) & (Y >= -r_bottom - extra) & (Y < 0)
        return mask

    body_in, body_out = body(0.0), body(wall)
    phantom[body_in] = NEMA_BACKGROUND
    phantom[body_out & ~body_in] = NEMA_COLD

    # Lung insert
    lung_x, lung_y, lung_r = 0.0, 35.0, 25.0
    phantom[(X - lung_x) ** 2 + (Y - lung_y) ** 2 <= lung_r**2] = NEMA_COLD

    # Spheres (1 mm cold wall)
    for _, diameter, angle, activity in NEMA_SPHERES:
        a = np.deg2rad(angle)
        x0 = lung_x + NEMA_SPHERE_RING_RADIUS_MM * np.cos(a)
        y0 = lung_y + NEMA_SPHERE_RING_RADIUS_MM * np.sin(a)
        r = diameter / 2
        d2 = (X - x0) ** 2 + (Y - y0) ** 2
        phantom[d2 <= (r + 1.0) ** 2] = NEMA_COLD
        phantom[d2 <= r**2] = activity

    return _resize(phantom[::-1, :], n).astype(np.float32)


def make_grayscale(n=300, levels=(1.00, 0.75, 0.50, 0.25, 0.00)):
    """Vertical bands of equal width with the given relative activities."""
    phantom = np.zeros((n, n), dtype=np.float32)
    width = n // len(levels)
    for i, level in enumerate(levels):
        phantom[:, i * width:(i + 1) * width] = level
    return phantom


def make_shepplogan(n=300):
    """Shepp-Logan phantom from scikit-image, resized to ``n x n``."""
    return _resize(shepp_logan_phantom().astype(np.float32), n).astype(np.float32)


def to_uint8(img):
    return np.round(np.clip(img, 0, 1) * 255).astype(np.uint8)


def save_png(img, path):
    """Save an image in [0, 1] as an 8-bit grayscale PNG."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(to_uint8(img)).save(path)
    return path


def load_phantom(name):
    """Load a phantom from ``data/`` and normalize it to [0, 1].

    ``name`` is a short name (``"nema"``, ``"grayscale"``, ``"shepplogan"``)
    or a path to any grayscale image.
    """
    path = DATA_DIR / PHANTOM_FILES[name] if name in PHANTOM_FILES else Path(name)
    image = io.imread(path, as_gray=True).astype(np.float32)
    return (image - image.min()) / (image.max() - image.min())
