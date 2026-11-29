"""Repository paths.

``ROOT`` is the folder that contains the ``spect_recon`` package, so the
notebooks work no matter which folder they are started from.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

# Short phantom names used throughout the notebooks -> file in data/
PHANTOM_FILES = {
    "nema": "phantom_nema300.png",
    "grayscale": "phantom_grayscale300.png",
    "shepplogan": "phantom_shepplogan300.png",
}
