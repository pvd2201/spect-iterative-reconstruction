# Reconstruction Algorithms

🌐 [Tiếng Việt](algorithms.vi.md) | **English**

This document summarizes the mathematical model and the algorithms implemented in the [`spect_recon`](../spect_recon/) package. Each section names the matching function in the code.

**Contents**
1. [Discrete imaging model](#1-discrete-imaging-model)
2. [Projection data and Poisson noise](#2-projection-data-and-poisson-noise)
3. [FBP](#3-fbp)
4. [MLEM](#4-mlem)
5. [OSEM](#5-osem)
6. [MAP-EM with the Median Root Prior (MRP)](#6-map-em-with-the-median-root-prior-mrp)
7. [OSEM-MRP](#7-osem-mrp)
8. [Image quality metrics](#8-image-quality-metrics)
9. [Limitations](#9-limitations)
10. [References](#10-references)

---

## Lookup table: formula → code

Each formula is tagged in the code with a `[Eq. ...]` label. If line numbers change, search for the label (Ctrl+F, or `grep -n "\[Eq\." spect_recon/*.py`).

| Tag | Formula | Thesis | Code | Verified by (`tests/test_principles.py`) |
|---|---|---|---|---|
| `[Eq. RADON]` | $Af$, Radon transform | (9)–(10) | [projection.py:15-17](../spect_recon/projection.py#L15-L17) | |
| `[Eq. BACKPROJ]` | $A^T y$, unfiltered back projection | (10) | [projection.py:20-27](../spect_recon/projection.py#L20-L27) | `test_backprojector_is_adjoint_up_to_a_constant` |
| `[Eq. SENS]` | $s = A^T\mathbf 1$ | (7)–(8) | [projection.py:30-32](../spect_recon/projection.py#L30-L32) | |
| `[Eq. POISSON]` | $g_i \sim \text{Poisson}(\text{counts}\cdot p_i/\sum p)$ | (43) | [projection.py:35-51](../spect_recon/projection.py#L35-L51) | `test_poisson_noise_is_unbiased` |
| `[Eq. FBP]` | Ramp-filtered back projection (library `iradon`) | – | [reconstruction.py:96-101](../spect_recon/reconstruction.py#L96-L101) | |
| `[Eq. LOGLIKE]` | $\sum_i [g_i\ln\bar g_i - \bar g_i]$ | (17) | [metrics.py:19-23](../spect_recon/metrics.py#L19-L23) | `test_mlem_loglikelihood_increases_monotonically` |
| `[Eq. MLEM]` | $f^{(k+1)} = \frac{f^{(k)}}{A^T\mathbf 1}A^T\big[\frac{g}{Af^{(k)}}\big]$ | (27), (44) | [reconstruction.py:130-132](../spect_recon/reconstruction.py#L130-L132) | `test_mlem_preserves_counts_and_positivity` |
| `[Eq. MRP]` | $P_j = 1 + \beta\frac{f_j - M_j}{M_j}$ | (40) | [reconstruction.py:104-113](../spect_recon/reconstruction.py#L104-L113) | `test_mrp_penalty_positive_for_beta_up_to_one`, `test_mrp_leaves_locally_monotonic_images_unchanged` |
| `[Eq. MAP-MRP]` | $f^{(k+1)} = f^{(k+1)}_{\text{MLEM}} / P(f^{(k)})$ | (41)–(42) | [reconstruction.py:134-137](../spect_recon/reconstruction.py#L134-L137) | `test_map_mrp_with_beta_zero_is_mlem` |
| `[Eq. SUBSETS]` | Interleaved subsets $\{r, r+S, \dots\}$ | (28)–(29) | [reconstruction.py:154-157](../spect_recon/reconstruction.py#L154-L157) | `test_subsets_partition_all_angles` |
| `[Eq. OSEM]` | $f^{(k,r)} = \frac{f^{(k,r-1)}}{A_{S_r}^T\mathbf 1}A_{S_r}^T\big[\frac{g_{S_r}}{A_{S_r}f^{(k,r-1)}}\big]$ | (33), (45) | [reconstruction.py:177-179](../spect_recon/reconstruction.py#L177-L179) | `test_osem_with_one_subset_is_mlem_and_map_mrp` |
| `[Eq. OSEM-MRP]` | $f^{(k+1)} = f^{(k,S)} / P(f^{(k)})$ | §2.4.5 | [reconstruction.py:175-183](../spect_recon/reconstruction.py#L175-L183) | `test_osem_with_one_subset_is_mlem_and_map_mrp` |
| `[Eq. RMSE]` | $\sqrt{\frac1N\sum(x-y)^2}$ | (11) | [metrics.py:8-10](../spect_recon/metrics.py#L8-L10) | |
| `[Eq. SSIM]` | SSIM (scikit-image) | (12) | [metrics.py:13-16](../spect_recon/metrics.py#L13-L16) | |

Entry points used by the notebooks: `sr.mlem` → [reconstruction.py:144](../spect_recon/reconstruction.py#L144), `sr.map_mrp` → [149](../spect_recon/reconstruction.py#L149), `sr.osem_mrp` → [160](../spect_recon/reconstruction.py#L160). MLEM and MAP-MRP share the loop `_em_iterations` ([122](../spect_recon/reconstruction.py#L122)).

**Written from the formulas vs. library calls.** All iterative algorithms (MLEM, OSEM, MAP-MRP, OSEM-MRP) are written directly from their formulas, together with the sensitivity map, noise simulation, log-likelihood, RMSE and profiles. The following come from libraries:
- the Radon projector (`skimage.transform.radon`);
- the unfiltered back projector (`iradon` with `filter_name=None`);
- the median filter (`scipy.ndimage.median_filter`);
- SSIM (`skimage.metrics.structural_similarity`);
- FBP (`iradon` with the ramp filter), which is only an analytic reference.

---

## 1. Discrete imaging model

The activity image is a vector $f = [f_1, \dots, f_J]^T$ of $J$ pixels, and the projection data form a vector $g = [g_1, \dots, g_I]^T$ of $I$ bins. They are linked by the system matrix $A$, where $a_{ij}$ is the probability that a photon emitted in pixel $j$ is detected in bin $i$:

$$\bar g_i = \sum_{j=1}^{J} a_{ij} f_j + r_i \qquad (\bar g = A f + r)$$

$\bar g_i$ is the expected count and $r_i$ is the background (scatter, randoms). In the ideal simulation, $r_i = 0$.

The code never builds $A$ explicitly. It uses these operators instead:

| Operation | Meaning | Function |
|---|---|---|
| $A f$ | Forward projection = Radon transform | `forward_project` |
| $A^T y$ | Unfiltered back projection | `back_project` |
| $s = A^T \mathbf 1$ | Sensitivity map | `sensitivity_map` |

The sensitivity $s_j = \sum_i a_{ij}$ measures how much pixel $j$ contributes to the data. It normalizes the back-projected correction.

**Radon transform.** For angle $\theta$ and detector position $s$:

$$p(s, \theta) = \int_{-\infty}^{+\infty} f(s\cos\theta - u\sin\theta,\; s\sin\theta + u\cos\theta)\, du$$

The repository uses 180 angles from 0° to 179° (`THETA`).

## 2. Projection data and Poisson noise

`simulate_measurement(image, counts, seed)` works in four steps:

1. Compute the ideal sinogram $p = \mathcal{R} f$.
2. Normalize it to a probability map $p_i / \sum_k p_k$ and multiply by `counts` to get the expected count in each bin.
3. Draw an independent sample in each bin: $g_i \sim \text{Poisson}(\text{counts} \cdot p_i / \sum_k p_k)$.
4. Rescale by $\sum_k p_k / \text{counts}$ back to the original intensity scale. The relative fluctuations are unchanged.

Fewer counts give more relative noise, because $\sigma/\mu = 1/\sqrt{\mu}$. The notebooks study four levels: $5\cdot10^5,\ 10^6,\ 5\cdot10^6,\ 10^7$.

## 3. FBP

FBP filters each projection with a ramp filter, then back-projects it:

$$f_{\text{FBP}} = \mathcal{R}^{\#}\big(\mathcal{F}^{-1}[\,|\omega|\, \mathcal{F}[p]\,]\big)$$

It is fast and non-iterative, but it ignores the Poisson statistics of the data. At low counts it produces strong noise and streaks. Function: `fbp`.

## 4. MLEM

**Likelihood.** If the bins are independent and Poisson distributed:

$$L(f) = \ln P(g \mid f) = \sum_{i=1}^{I} \big[\, g_i \ln \bar g_i - \bar g_i - \ln g_i! \,\big]$$

MLEM maximizes $L$ with the Expectation–Maximization algorithm. The E-step redistributes the measured counts to the pixels in proportion to their contributions. The M-step maximizes the expected complete-data likelihood. Together they give the multiplicative update:

$$f_j^{(k+1)} = \frac{f_j^{(k)}}{\sum_i a_{ij}} \sum_i a_{ij} \frac{g_i}{\sum_{j'} a_{ij'} f_{j'}^{(k)}}
\qquad\Longleftrightarrow\qquad
f^{(k+1)} = \frac{f^{(k)}}{A^T \mathbf 1}\; A^T\!\left[\frac{g}{A f^{(k)}}\right]$$

```mermaid
flowchart TD
    G[/"Measured data g"/] --> S["Sensitivity s = Aᵀ1<br/>(once, before the loop)"]
    S --> I["Initialize f(0) = 1, k = 0"]
    I --> F["Current image f(k)"]
    F --> P["Forward project: ḡ = A f(k)"]
    P --> R["Ratio: g / ḡ"]
    R --> B["Back project: c = Aᵀ[g / ḡ]"]
    B --> U["Update: f(k+1) = f(k) · c / s"]
    F -.->|"f(k)"| U
    U --> Q{"k + 1 < NITER ?"}
    Q -- Yes --> K["k ← k + 1"]
    K --> F
    Q -- No --> O[/"Output: last image and<br/>image at the lowest-RMSE iteration"/]
```

In the code, $\varepsilon = 10^{-6}$ is added to the denominator $\bar g$, and the updated image is kept $\ge \varepsilon$ (tag `[Eq. MLEM]`).

Properties of MLEM:
- The image stays non-negative and the total counts are preserved.
- The log-likelihood increases monotonically.
- With noisy data, the RMSE against the true image **decreases and then increases again**, because later iterations start fitting the noise. Reconstruction must therefore stop early. In the simulations, the best iteration is the one with the lowest RMSE.

The initial image is $f^{(0)} = \mathbf 1$. Function: `mlem`. A small constant $\varepsilon = 10^{-6}$ avoids division by zero, and the image is kept $\ge \varepsilon$.

## 5. OSEM

OSEM (Hudson & Larkin, 1994) splits the angles into $S$ disjoint subsets. The repository uses interleaved subsets: subset $r$ contains the angles $\{r, r+S, r+2S, \dots\}$ (`make_subsets`). The image is updated once per subset:

$$f^{(k, r)} = \frac{f^{(k, r-1)}}{A_{S_r}^T \mathbf 1}\; A_{S_r}^T\!\left[\frac{g_{S_r}}{A_{S_r} f^{(k, r-1)}}\right],
\qquad r = 1, \dots, S$$

```mermaid
flowchart TD
    G[/"Measured data g"/] --> D["Split the angles into S subsets S₁ … S_S<br/>compute s_r = A_Srᵀ1 for each (once)"]
    D --> I["Initialize f = 1, k = 0"]
    I --> J["r = 1"]
    J --> P["Forward project on subset: ḡ = A_Sr f"]
    P --> R["Ratio: g_Sr / ḡ"]
    R --> B["Back project on subset: c = A_Srᵀ[g_Sr / ḡ]"]
    B --> U["Update immediately: f ← f · c / s_r"]
    U --> QR{"r < S ?"}
    QR -- Yes --> NR["r ← r + 1"]
    NR --> P
    QR -- No --> QK{"k + 1 < NITER ?"}
    QK -- Yes --> NK["k ← k + 1"]
    NK --> J
    QK -- No --> O[/"Output"/]
```

Difference from MLEM: the image is updated **after every subset**, and the next subset starts from that updated image. With $S = 1$, this chart is the MLEM chart.

One OSEM iteration performs $S$ image updates at roughly the cost of one MLEM iteration, so OSEM converges about $S$ times faster. The trade-off: when $S$ is too large, each subset has too few angles and the image gets noisier.

## 6. MAP-EM with the Median Root Prior (MRP)

**MAP.** Using Bayes' theorem with a Gibbs prior $P(f) \propto e^{-\beta U(f)}$, the reconstruction maximizes the posterior:

$$\Phi(f) = \ln P(g \mid f) - \beta\, U(f)$$

**One-Step-Late (Green, 1990).** The derivative of $U$ is evaluated at the previous image:

$$f_j^{(k+1)} = \frac{f_j^{(k)}}{\sum_i a_{ij} + \beta \,\dfrac{\partial U(f)}{\partial f_j}\Big|_{f = f^{(k)}}} \sum_i a_{ij}\frac{g_i}{\sum_{j'} a_{ij'} f_{j'}^{(k)}}$$

**MRP (Alenius & Ruotsalainen, 1997).** MRP assumes that the true image is **locally monotonic**, so it stays close to its own local median. The derivative is replaced by the relative deviation from the median:

$$\frac{\partial U}{\partial f_j} \;\to\; \frac{f_j^{(k)} - M_j}{M_j}, \qquad M_j = \operatorname{median}\{ f_l^{(k)} : l \in \mathcal N_j \}$$

where $\mathcal N_j$ is the $w \times w$ window around pixel $j$. As a result, the MLEM update is **divided by a penalty**:

$$\boxed{\; f_j^{(k+1)} = \frac{f_{j,\text{MLEM}}^{(k+1)}}{1 + \beta \,\dfrac{f_j^{(k)} - M_j}{M_j}} \;}$$

Functions: `map_mrp`, `mrp_penalty`.

```mermaid
flowchart TD
    G[/"Measured data g"/] --> S["Sensitivity s = Aᵀ1 (once)"]
    S --> I["Initialize f(0) = 1, k = 0"]
    I --> F["Current image f(k)"]
    F --> P["Forward project: ḡ = A f(k)"]
    P --> B["Back project: c = Aᵀ[g / ḡ]"]
    B --> U["MLEM step: f_MLEM = f(k) · c / s"]
    F --> M["Median of the w × w window of the old image:<br/>M = median(f(k))"]
    M --> PEN["Penalty:<br/>P = 1 + β (f(k) − M) / M"]
    U --> D["f(k+1) = f_MLEM / P"]
    PEN --> D
    D --> Q{"k + 1 < NITER ?"}
    Q -- Yes --> K["k ← k + 1"]
    K --> F
    Q -- No --> O[/"Output"/]
```

The left branch is one MLEM step. The right branch computes the penalty **from the old image f(k)**, which is what One-Step-Late means. The two branches meet at the division. With $\beta = 0$, $P = 1$ and the chart reduces to MLEM.

How it behaves:
- Pixels above their local median (spot-like noise) are **reduced**. Pixels below it are **increased**.
- Edges and regions large enough to survive the median filter are barely penalized. MRP therefore separates signal from noise by **spatial size**, not by amplitude.
- A large window (7 × 7) treats small structures, such as the 13 mm NEMA sphere, as noise, so they shrink and lose intensity.
- A larger β gives smoother images but loses detail. $\beta = 0$ is plain MLEM.
- A locally monotonic image (e.g. a linear ramp) is a **fixed point** of the prior: $M_j = f_j$, so the penalty is 1.

**Valid range of β.** Since $f_j \ge 0$, $(f_j - M_j)/M_j \ge -1$, so the penalty is $\ge 1 - \beta$. For $\beta \le 1$ it is **always positive** and the algorithm is well defined. For $\beta > 1$, pixels with $f_j < M_j(1 - 1/\beta)$ (typically at the edges of cold regions) get a penalty ≤ 0. The code clips it to $\varepsilon$, so the pixel is multiplied by about $1/\varepsilon$ and the image diverges. You can still try β > 1 for exploration. If a non-positive penalty occurs, `summary()` prints a warning and the count is stored in `n_penalty_clipped`.

Unlike MLEM, the RMSE of MAP-MRP **stabilizes** after convergence. MAP-MRP converges slowly, though: about 200 iterations for NEMA at $5\cdot10^6$ counts. If the lowest RMSE is at the last iteration, `summary()` reports that the reconstruction has not converged.

## 7. OSEM-MRP

Following Seret (1998), OSEM-MRP runs one OSEM pass over all $S$ subsets and then applies the MRP penalty **once**. The penalty follows One-Step-Late: it is evaluated on the image **at the start of the iteration**, exactly as in MAP-MRP:

```
for each iteration k:
    f_old ← f
    for each subset r = 1..S:
        f ← f / (A_Srᵀ 1) · A_Srᵀ [ g_Sr / (A_Sr f) ]
    M ← median_filter(f_old, w × w)
    f ← f / (1 + β (f_old − M) / M)
```

```mermaid
flowchart TD
    G[/"Measured data g"/] --> D["Split into S subsets, compute s_r = A_Srᵀ1 (once)"]
    D --> I["Initialize f = 1, k = 0"]
    I --> F["Image at the start of the iteration f(k)"]
    F --> SUB["One OSEM pass over all S subsets<br/>(chart in §5) → f(k,S)"]
    F --> M["Median of the w × w window of the start image:<br/>M = median(f(k))"]
    M --> PEN["Penalty:<br/>P = 1 + β (f(k) − M) / M"]
    SUB --> D2["f(k+1) = f(k,S) / P"]
    PEN --> D2
    D2 --> Q{"k + 1 < NITER ?"}
    Q -- Yes --> K["k ← k + 1"]
    K --> F
    Q -- No --> O[/"Output"/]
```

Function: `osem_mrp`. Two special cases are checked in `tests/`:
- $S = 1$ gives MAP-MRP.
- $\beta = 0$ gives OSEM.

> Evaluating the penalty on the freshly updated image, $f/P(f)$, would turn it into a post-filter instead of One-Step-Late. With that version, $S = 1$ would no longer reproduce MAP-MRP.

**Timing.** `ReconResult.time` starts before the sensitivity maps and subsets are prepared, and it **excludes** the time spent computing RMSE/SSIM. `ReconResult.time_with_metrics` includes it. SSIM on a 300 × 300 image takes about 4 ms, while one iteration takes about 0.8 s, so the two values are very close.

## 8. Image quality metrics

| Metric | Definition | Function |
|---|---|---|
| RMSE | $\sqrt{\frac1N \sum_n (x_n - y_n)^2}$, lower is better | `rmse` |
| SSIM | $\dfrac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2+\mu_y^2+C_1)(\sigma_x^2+\sigma_y^2+C_2)}$, closer to 1 is better | `ssim` |
| Log-likelihood | $\sum_i [g_i \ln \bar g_i - \bar g_i]$ | `poisson_loglike` |
| Line profile | Intensity along the central row (optionally averaged over several rows) | `line_profile` |
| Circular profile | Intensity along the 57.2 mm circle through the six NEMA sphere centres | `circular_profile` |

Phantoms are normalized to [0, 1], so SSIM uses `data_range = 1`. Profiles are min–max normalized individually to compare their **shapes**.

## 9. Limitations

- The projector is an ideal 2D parallel-beam Radon transform. Attenuation, Compton scatter and the distance-dependent collimator response are not modelled.
- RMSE and SSIM need the ground truth, so they only work in simulation. Real data need other stopping rules or metrics, such as contrast, background noise or lesion detectability.

## 10. References

1. L. A. Shepp, Y. Vardi, "Maximum Likelihood Reconstruction for Emission Tomography", *IEEE TMI*, 1(2), 113–122, 1982.
2. K. Lange, R. Carson, "EM reconstruction algorithms for emission and transmission tomography", *J. Comput. Assist. Tomogr.*, 8(2), 306–316, 1984.
3. H. M. Hudson, R. S. Larkin, "Accelerated Image Reconstruction Using Ordered Subsets of Projection Data", *IEEE TMI*, 13(4), 601–609, 1994.
4. P. J. Green, "Bayesian Reconstructions from Emission Tomography Data Using a Modified EM Algorithm", *IEEE TMI*, 9(1), 84–93, 1990.
5. S. Alenius, U. Ruotsalainen, "Bayesian image reconstruction for emission tomography based on median root prior", *Eur. J. Nucl. Med.*, 24(3), 258–265, 1997.
6. A. Seret, "Median root prior and ordered subsets in Bayesian image reconstruction of single-photon emission tomography", *Eur. J. Nucl. Med.*, 25(3), 215–219, 1998.
7. P. P. Bruyant, "Analytic and Iterative Reconstruction Algorithms in SPECT", *J. Nucl. Med.*, 43(10), 1343–1358, 2002.
8. NEMA NU 1-2018, *Performance Measurements of Gamma Cameras*, 2018.
