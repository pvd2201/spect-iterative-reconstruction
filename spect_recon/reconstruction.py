"""Reconstruction algorithms (thesis chapter II).

    fbp       : filtered back projection (reference analytic method)
    mlem      : MLEM, eq. (27)/(44)
    map_mrp   : MAP-EM with the Median Root Prior, One-Step-Late, eq. (41)-(42)
    osem_mrp  : OSEM, eq. (33)/(45), with the MRP penalty applied once per
                full pass over the subsets (Seret, 1998)

The iterative functions return a ``ReconResult``. When a ``reference``
(ground-truth phantom) is given, RMSE and SSIM are recorded at every
iteration and the image with the lowest RMSE is kept as ``best_image``.
"""

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import median_filter
from skimage.transform import iradon

from . import metrics
from .projection import THETA, back_project, forward_project, sensitivity_map

EPS = 1e-6


@dataclass
class ReconResult:
    method: str
    image: np.ndarray                       # image after the last iteration
    best_image: np.ndarray = None           # image at the iteration with the lowest RMSE
    best_iter: int = None                   # 1-based
    rmse: list = field(default_factory=list)
    ssim: list = field(default_factory=list)
    loglike: list = field(default_factory=list)
    time: list = field(default_factory=list)              # cumulative reconstruction time (s), metrics excluded
    time_with_metrics: list = field(default_factory=list)  # cumulative wall time (s), metrics included
    n_penalty_clipped: int = 0              # MRP penalty <= 0 (only possible for beta > 1), summed over iterations

    @property
    def converged(self):
        """False when the lowest RMSE is at the last iteration (RMSE still decreasing)."""
        return self.best_iter is not None and self.best_iter < len(self.rmse)

    @property
    def best_rmse(self):
        return self.rmse[self.best_iter - 1] if self.best_iter else None

    @property
    def best_ssim(self):
        return self.ssim[self.best_iter - 1] if self.best_iter else None

    @property
    def best_time(self):
        return self.time[self.best_iter - 1] if self.best_iter else None

    def summary(self):
        if not self.best_iter:
            text = f"{self.method}: {len(self.time)} vòng lặp"
        else:
            text = (f"{self.method:9s}| RMSE nhỏ nhất: vòng {self.best_iter} | RMSE = {self.best_rmse:.5f}"
                    f" | SSIM = {self.best_ssim:.5f} | Thời gian = {self.best_time:.2f} s")
            if not self.converged:
                text += "\n          ⚠ RMSE vẫn giảm ở vòng cuối: chưa hội tụ, nên tăng NITER"
        if self.n_penalty_clipped:
            text += (f"\n          ⚠ Hệ số phạt MRP ≤ 0 tại {self.n_penalty_clipped} lượt pixel (do β > 1):"
                     " ảnh có thể phân kỳ")
        return text


class _Tracker:
    """Records metrics per iteration; metric time is excluded from ``time``."""

    def __init__(self, result, reference, measured, theta, track_loglike):
        self.r, self.ref, self.g, self.theta, self.track_loglike = result, reference, measured, theta, track_loglike
        self.start = time.perf_counter()
        self.metric_time = 0.0
        self.best = np.inf

    def __call__(self, k, x):
        t0 = time.perf_counter()
        self.r.time.append(t0 - self.start - self.metric_time)
        if self.track_loglike:
            self.r.loglike.append(metrics.poisson_loglike(self.g, forward_project(x, self.theta)))
        if self.ref is not None:
            e = metrics.rmse(self.ref, x)
            self.r.rmse.append(e)
            self.r.ssim.append(metrics.ssim(self.ref, x))
            if e < self.best:
                self.best, self.r.best_iter, self.r.best_image = e, k + 1, x.copy()
        t1 = time.perf_counter()
        self.metric_time += t1 - t0
        self.r.time_with_metrics.append(t1 - self.start)


def fbp(measured, theta=THETA, filter_name="ramp"):
    return iradon(measured, theta, filter_name=filter_name, circle=False)


def mrp_penalty(x, beta, window=5, eps=EPS):
    """MRP penalty 1 + beta * (x - M) / M, where M is the median of each
    ``window x window`` neighbourhood of ``x`` (eq. 40-41).

    Since x >= 0, the penalty is >= 1 - beta, so it is always positive for
    beta <= 1. For beta > 1 it becomes <= 0 where x < M (1 - 1/beta); it is
    then clipped to ``eps``, which multiplies that pixel by ~1/eps (divergence).
    """
    med = median_filter(x, size=window, mode="reflect")
    return np.maximum(1 + beta * (x - med) / (med + eps), eps)


def _apply_mrp(update, x, beta, window, result):
    penalty = mrp_penalty(x, beta, window)
    result.n_penalty_clipped += int((penalty <= EPS).sum())
    return update / penalty


def _em_iterations(measured, theta, niter, beta, window, reference, track_loglike, method):
    result = ReconResult(method=method, image=None)
    track = _Tracker(result, reference, measured, theta, track_loglike)

    sens = sensitivity_map(measured.shape, theta)
    x = np.ones_like(sens, dtype=np.float32) if reference is None else np.ones_like(reference)
    for k in range(niter):
        ratio = measured / (forward_project(x, theta) + EPS)
        update = np.maximum(x * back_project(ratio, theta) / sens, EPS)
        if beta:
            # One-Step-Late: the penalty uses the image of the previous iteration
            update = _apply_mrp(update, x, beta, window, result)
        x = np.maximum(update, EPS)
        track(k, x)

    result.image = x
    return result


def mlem(measured, theta=THETA, niter=30, reference=None, track_loglike=False):
    """MLEM reconstruction starting from a uniform image of ones."""
    return _em_iterations(measured, theta, niter, 0.0, None, reference, track_loglike, "MLEM")


def map_mrp(measured, theta=THETA, niter=30, beta=1.2, window=5, reference=None, track_loglike=False):
    """MAP-EM with the Median Root Prior (One-Step-Late)."""
    return _em_iterations(measured, theta, niter, beta, window, reference, track_loglike, "MAP-MRP")


def make_subsets(n_angles, n_subsets):
    """Interleaved, non-overlapping angle subsets: {0, S, 2S, ...}, {1, S+1, ...}, ..."""
    return [np.arange(s, n_angles, n_subsets) for s in range(n_subsets)]


def osem_mrp(measured, theta=THETA, niter=30, n_subsets=6, beta=1.2, window=5, reference=None):
    """OSEM with the MRP penalty applied after each full pass over the subsets.

    ``beta=0`` gives plain OSEM. Note: as in the thesis code, the penalty is
    computed from the image obtained after the last subset of the current
    iteration (not from the image of the previous iteration as in MAP-MRP).
    """
    result = ReconResult(method="OSEM-MRP" if beta else "OSEM", image=None)
    track = _Tracker(result, reference, measured, theta, False)   # timer starts before subset preparation

    subsets = make_subsets(len(theta), n_subsets)
    sens_subs = [sensitivity_map(measured[:, idx].shape, theta[idx]) for idx in subsets]

    x = np.ones_like(sens_subs[0], dtype=np.float32) if reference is None else np.ones_like(reference)
    for k in range(niter):
        for idx, sens in zip(subsets, sens_subs):
            ratio = measured[:, idx] / (forward_project(x, theta[idx]) + EPS)
            x = np.maximum(x * back_project(ratio, theta[idx]) / sens, EPS)
        if beta:
            x = np.maximum(_apply_mrp(x, x, beta, window, result), EPS)
        track(k, x)

    result.image = x
    return result
