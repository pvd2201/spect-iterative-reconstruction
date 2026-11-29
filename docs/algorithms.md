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
flowchart LR
    A["Current estimate f(k)"] --> B["Forward project A·f"]
    B --> C["Ratio g / A·f"]
    C --> D["Back project Aᵀ"]
    D --> E["Divide by sensitivity Aᵀ1"]
    E --> F["Multiply by f(k) → f(k+1)"]
    F --> A
```

Properties of MLEM:
- The image stays non-negative and the total counts are preserved.
- The log-likelihood increases monotonically.
- With noisy data, the RMSE against the true image **decreases and then increases again**, because later iterations start fitting the noise. Reconstruction must therefore stop early. In the simulations, the best iteration is the one with the lowest RMSE.

The initial image is $f^{(0)} = \mathbf 1$. Function: `mlem`. A small constant $\varepsilon = 10^{-6}$ avoids division by zero, and the image is kept $\ge \varepsilon$.

## 5. OSEM

OSEM (Hudson & Larkin, 1994) splits the angles into $S$ disjoint subsets. The repository uses interleaved subsets: subset $r$ contains the angles $\{r, r+S, r+2S, \dots\}$ (`make_subsets`). The image is updated once per subset:

$$f^{(k, r)} = \frac{f^{(k, r-1)}}{A_{S_r}^T \mathbf 1}\; A_{S_r}^T\!\left[\frac{g_{S_r}}{A_{S_r} f^{(k, r-1)}}\right],
\qquad r = 1, \dots, S$$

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

How it behaves:
- Pixels above their local median (spot-like noise) are **reduced**. Pixels below it are **increased**.
- Edges and regions large enough to survive the median filter are barely penalized. MRP therefore separates signal from noise by **spatial size**, not by amplitude.
- A large window (7 × 7) treats small structures, such as the 13 mm NEMA sphere, as noise, so they shrink and lose intensity.
- A larger β gives smoother images but loses detail. $\beta = 0$ is plain MLEM.

The thesis uses $w = 5$ and $\beta = 1.2$ (studied in notebook 04). Unlike MLEM, the RMSE of MAP-MRP **stabilizes** after convergence, so the stopping point matters less.

## 7. OSEM-MRP

Following Seret (1998), OSEM-MRP runs one OSEM pass over all $S$ subsets and then applies the MRP penalty **once**:

```
for each iteration k:
    for each subset r = 1..S:
        f ← f / (A_Srᵀ 1) · A_Srᵀ [ g_Sr / (A_Sr f) ]
    M ← median_filter(f, w × w)
    f ← f / (1 + β (f − M) / M)
```

Function: `osem_mrp`.

> **Implementation note.** In OSEM-MRP, the code computes $M$ and $f$ in the penalty from the image **after** the subset updates. In MAP-MRP, they come from the previous iteration (strict One-Step-Late). The repository keeps this behaviour so that the results match the thesis.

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
