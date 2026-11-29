# Usage Guide

🌐 [Tiếng Việt](usage.vi.md) | **English**

1. [Installation](#1-installation)
2. [Opening the repository in VS Code](#2-opening-the-repository-in-vs-code)
3. [Running the notebooks](#3-running-the-notebooks)
4. [Changing parameters](#4-changing-parameters)
5. [Using the `spect_recon` package](#5-using-the-spect_recon-package)
6. [Adding a phantom or an algorithm](#6-adding-a-phantom-or-an-algorithm)
7. [Saving changes to GitHub](#7-saving-changes-to-github)
8. [Checking the implementation](#8-checking-the-implementation)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. Installation

You need **Python 3.10+** (for example through [Anaconda](https://www.anaconda.com/download)) and **Git**.

```bash
git clone https://github.com/pvd2201/spect-iterative-reconstruction.git
cd spect-iterative-reconstruction
pip install -r requirements.txt
```

## 2. Opening the repository in VS Code

1. Install [VS Code](https://code.visualstudio.com/) with Microsoft's **Python** and **Jupyter** extensions.
2. Use **File → Open Folder…** and open the whole `spect-iterative-reconstruction` folder, not a single `.ipynb` file.
3. Open a notebook in `notebooks/`, click **Select Kernel** (top right), and pick the Python environment that has the packages installed.

## 3. Running the notebooks

Run the notebooks in numerical order. The order follows chapter III of the thesis:

| Notebook | Content | Approx. time |
|---|---|---|
| `01_phantoms` | Build the 3 phantoms, view sinograms | < 1 min |
| `02_FBP_vs_MLEM` | FBP vs. MLEM, convergence, count-level study | ~10 min |
| `03_MLEM_vs_MAP-MRP` | MLEM vs. MAP-MRP, profiles, count-level study | ~25 min |
| `04_MRP_parameter_survey` | Effect of the median window and β | ~25 min |
| `05_MAP-MRP_vs_OSEM-MRP` | Speed and quality of OSEM-MRP | ~10 min (+ Table 3 if enabled) |

- Use **Run All**, or press `Shift + Enter` to run one cell at a time.
- The phantom images are already in `data/`, so **notebook 01 is optional**.
- The first cell of each notebook finds the repository root automatically. You never need to edit paths.

## 4. Changing parameters

Every notebook has a **parameters** cell near the top. Edit it and run the notebook again:

```python
PHANTOM = "nema"          # "nema" | "grayscale" | "shepplogan"
COUNTS = int(5e6)         # total counts
NITER = 30                # number of iterations
BETA = 0.8                # MRP weight (β ≤ 1 keeps the penalty positive)
WINDOW = 5                # median window size
SEED = 0                  # fixed noise; None = new noise realization on every run
```

- Methods compared within a notebook always share **the same noisy sinogram**.
- The circular profile is only drawn for the NEMA phantom.
- Notebook 05: increase `NITER` if it warns that MAP-MRP reached its best RMSE at the last iteration. Set `RUN_SUBSET_SWEEP = True` to reproduce Table 3.

## 5. Using the `spect_recon` package

All algorithms live in [`spect_recon`](../spect_recon/), which keeps the notebooks short. A minimal example, run from the repository root:

```python
import spect_recon as sr

image = sr.load_phantom("nema")                                  # [0, 1], 300 × 300
measured, _ = sr.simulate_measurement(image, counts=int(1e6), seed=0)

res = sr.map_mrp(measured, niter=200, beta=0.8, window=5, reference=image)
print(res.summary())          # best iteration, RMSE, SSIM, time
best = res.best_image         # image at the lowest-RMSE iteration
res.rmse, res.ssim            # per-iteration values
```

| Module | Content |
|---|---|
| `phantoms.py` | `make_nema`, `make_grayscale`, `make_shepplogan`, `load_phantom`, `save_png` |
| `projection.py` | `forward_project`, `back_project`, `sensitivity_map`, `simulate_measurement` |
| `reconstruction.py` | `fbp`, `mlem`, `map_mrp`, `osem_mrp`, `mrp_penalty`, `ReconResult` |
| `metrics.py` | `rmse`, `ssim`, `poisson_loglike`, `line_profile`, `circular_profile` |
| `plotting.py` | Shared plotting helpers for the notebooks |

Without `reference` (no ground truth), the functions only return the final image `res.image`.

## 6. Adding a phantom or an algorithm

**New phantom**
1. Add a `make_<name>()` function to `spect_recon/phantoms.py`. It should return a 300 × 300 array with values in [0, 1].
2. Register its file name in `PHANTOM_FILES` in `spect_recon/paths.py`.
3. Call it from `01_phantoms.ipynb` to save the image to `data/`, then set `PHANTOM = "<name>"` in the other notebooks.

You can also pass any image path directly: `sr.load_phantom("path/to/image.png")`.

**New algorithm.** Add a function to `spect_recon/reconstruction.py` that returns a `ReconResult`, and use `_Tracker` to record RMSE/SSIM/time per iteration. Then add a notebook `06_...ipynb` with the same layout: setup, parameters, reconstruction, plots.

## 7. Saving changes to GitHub

```bash
git pull                          # get the latest version first
git status                        # see what changed
git add .
git commit -m "Short description"
git push
```

For larger changes, work on a branch (`git checkout -b my-branch`, then `git push -u origin my-branch`) and open a pull request on GitHub.

## 8. Checking the implementation

```bash
python -m pytest -q
```

`tests/test_principles.py` checks the algorithms against their theory (adjoint projector, monotonic log-likelihood, MAP-MRP with β = 0 equals MLEM, OSEM-MRP with one subset equals MAP-MRP, positivity of the MRP penalty). Run it after every change to `spect_recon/`. It needs `pip install pytest`.

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'skimage'` | The selected kernel lacks the packages. Run `pip install -r requirements.txt` in that environment |
| `StopIteration` in the setup cell | The notebook is outside the repository. Open the whole repository folder |
| `FileNotFoundError: ... data/phantom_...png` | Run `01_phantoms.ipynb` to regenerate the images |
| Very slow | Reduce `NITER`, `COUNT_LEVELS` or `BETAS` |
| Different results on every run | Set `SEED` to an integer instead of `None` |
