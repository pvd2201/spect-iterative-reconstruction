"""spect_recon — simulation and iterative reconstruction of 2D SPECT data.

Modules
-------
paths          : locate the repository and the ``data/`` folder
phantoms       : build, save and load the digital phantoms (NEMA, grayscale, Shepp-Logan)
projection     : Radon forward/back projection and Poisson noise simulation
reconstruction : FBP, MLEM, MAP-MRP and OSEM-MRP
metrics        : RMSE, SSIM, Poisson log-likelihood and intensity profiles
plotting       : figures shared by the notebooks
"""

from .paths import ROOT, DATA_DIR, PHANTOM_FILES
from .phantoms import load_phantom, make_nema, make_grayscale, make_shepplogan, save_png
from .projection import THETA, forward_project, back_project, sensitivity_map, simulate_measurement
from .reconstruction import ReconResult, fbp, mlem, map_mrp, osem_mrp, mrp_penalty, make_subsets
from .metrics import rmse, ssim, poisson_loglike, normalize_minmax, line_profile, circular_profile

__all__ = [
    "ROOT", "DATA_DIR", "PHANTOM_FILES",
    "load_phantom", "make_nema", "make_grayscale", "make_shepplogan", "save_png",
    "THETA", "forward_project", "back_project", "sensitivity_map", "simulate_measurement",
    "ReconResult", "fbp", "mlem", "map_mrp", "osem_mrp", "mrp_penalty", "make_subsets",
    "rmse", "ssim", "poisson_loglike", "normalize_minmax", "line_profile", "circular_profile",
]
