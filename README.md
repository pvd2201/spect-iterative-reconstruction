# Iterative Reconstruction for SPECT Imaging

🌐 **English** | [Tiếng Việt](README.vi.md)

Simulation and evaluation of iterative image reconstruction methods for 2D SPECT: **MLEM**, **MAP-MRP** (MAP-EM with the Median Root Prior) and **OSEM-MRP**, with **FBP** as the analytic reference. They are tested on three digital phantoms (NEMA NU 1-2018, grayscale, Shepp–Logan) at several photon-count levels.

This repository accompanies the graduation thesis *"Evaluation of SPECT image reconstruction using iterative algorithms on typical phantoms"* (Hanoi University of Science and Technology, 2026).

## Highlights
- All algorithms are in one small Python package, [`spect_recon`](spect_recon/). Each notebook is a short, self-contained experiment.
- Notebooks are numbered in the order of the thesis results (chapter III).
- Each notebook has its own parameters cell (phantom, counts, iterations, β, window size, number of subsets).
- Methods within an experiment share the same Poisson noise realization, with a fixed seed for reproducibility.

## Workflow

```mermaid
flowchart LR
    P["Phantom<br/>(data/*.png)"] --> R["Radon transform<br/>sinogram"]
    R --> N["Poisson noise<br/>(counts)"]
    N --> FBP & MLEM & MAP["MAP-MRP"] & OS["OSEM-MRP"]
    FBP & MLEM & MAP & OS --> E["RMSE · SSIM ·<br/>log-likelihood · profiles"]
```

## Repository structure
```
spect-iterative-reconstruction/
├── README.md / README.vi.md
├── requirements.txt
├── data/                          # input phantoms, 8-bit PNG, 300 × 300
│   ├── phantom_nema300.png
│   ├── phantom_grayscale300.png
│   └── phantom_shepplogan300.png
├── docs/
│   ├── algorithms.md / .vi.md     # theory: model, MLEM, OSEM, MAP-EM, MRP, metrics
│   └── usage.md / .vi.md          # how to install, run, modify and extend
├── spect_recon/                   # shared code
│   ├── paths.py                   # repository and data paths
│   ├── phantoms.py                # build / save / load phantoms
│   ├── projection.py              # Radon projector, sensitivity, Poisson noise
│   ├── reconstruction.py          # fbp, mlem, map_mrp, osem_mrp
│   ├── metrics.py                 # rmse, ssim, log-likelihood, profiles
│   └── plotting.py                # shared figures
├── tests/
│   └── test_principles.py     # checks against the theory
└── notebooks/
    ├── 01_phantoms.ipynb
    ├── 02_FBP_vs_MLEM.ipynb
    ├── 03_MLEM_vs_MAP-MRP.ipynb
    ├── 04_MRP_parameter_survey.ipynb
    └── 05_MAP-MRP_vs_OSEM-MRP.ipynb
```

| Notebook | Experiment | Thesis |
|---|---|---|
| `01_phantoms` | Build the NEMA, grayscale and Shepp–Logan phantoms; sinograms | 2.4.1–2.4.2 |
| `02_FBP_vs_MLEM` | FBP vs. MLEM: images, profiles, convergence (RMSE, SSIM, log-likelihood), count levels | 3.1, 3.2.1–3.2.3 |
| `03_MLEM_vs_MAP-MRP` | MLEM vs. MAP-MRP: images, profiles, convergence, count levels | 3.1, 3.2.1–3.2.4 |
| `04_MRP_parameter_survey` | Effect of the median window (3, 5, 7) and β (0–2) | 2.4.5, 3.2.5 |
| `05_MAP-MRP_vs_OSEM-MRP` | Speed vs. quality of OSEM-MRP; number-of-subsets study | 3.2.6 |

## Quick start
```bash
git clone https://github.com/pvd2201/spect-iterative-reconstruction.git
cd spect-iterative-reconstruction
pip install -r requirements.txt
```
Open the folder in VS Code (or run `jupyter lab`) and run the notebooks in `notebooks/` in order. The phantoms are already in `data/`.

Using the package directly:
```python
import spect_recon as sr

image = sr.load_phantom("nema")
measured, _ = sr.simulate_measurement(image, counts=int(5e6), seed=0)
res = sr.map_mrp(measured, niter=200, beta=0.8, window=5, reference=image)
print(res.summary())
```

See the **[usage guide](docs/usage.md)** for details, and **[algorithms](docs/algorithms.md)** for the theory.

## Default settings
All parameters can be changed in the parameters cell of each notebook. The defaults are only starting points for exploring the algorithms.

| Item | Default |
| --- | --- |
| Image size | 300 × 300 pixels (1 mm/pixel) |
| Projection angles | 0°–179°, 1° step (180 angles) |
| Count levels | 5·10⁵, 1·10⁶, 5·10⁶, 1·10⁷ |
| MRP median window / β | 5 × 5 / 0.8 (the penalty is guaranteed positive for β ≤ 1) |
| OSEM subsets | 6 (sweep: 3–30) |

## Verifying the implementation
Every formula is tagged in the code with an `[Eq. ...]` label. The **[formula → code lookup table](docs/algorithms.md#lookup-table-formula--code)** gives, for each formula, the file and line range that implement it and the test that checks it.

`tests/test_principles.py` checks that the code follows the theory:
- the back projector is the adjoint of the projector up to a constant;
- the Poisson noise is unbiased;
- the MLEM log-likelihood increases monotonically, and MLEM preserves counts and positivity;
- MAP-MRP with β = 0 equals MLEM, and OSEM-MRP with one subset equals MAP-MRP;
- the MRP penalty is positive for β ≤ 1, and a locally monotonic image is a fixed point of the prior.

```bash
python -m pytest -q
```

## Findings of the thesis
- **FBP** is the most affected by noise, especially at low counts.
- **MLEM** reaches its best RMSE after a few iterations and then degrades as noise is amplified, even though the log-likelihood keeps increasing.
- **MAP-MRP** suppresses noise while preserving edges, and its RMSE/SSIM stay stable after convergence. A median window that is too large (7 × 7) shrinks small structures such as the 13 mm sphere.
- **OSEM-MRP** cuts computation time by 68.5 % (3 subsets) up to 95.1 % (30 subsets) compared with MAP-MRP. Image quality drops as the number of subsets grows, so speed must be traded against quality.

## Limitations
The projector is an ideal 2D parallel-beam Radon transform. Attenuation, scatter and collimator response are not modelled. RMSE and SSIM require a known ground truth, so they only apply to simulations.

## Requirements
Python ≥ 3.10, NumPy, SciPy, scikit-image, Matplotlib, Pillow, Jupyter (`requirements.txt`).

## Author
Phạm Văn Dương, Biomedical Physics, School of Engineering Physics, Hanoi University of Science and Technology.
Supervisor: Assoc. Prof. Dr. Nguyễn Văn Thái.
