"""Figures shared by the notebooks (labels in Vietnamese, as in the thesis)."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .metrics import circle_coordinates, circular_profile, line_profile, nema_ring_radius_px

COUNT_LABELS = {int(5e5): r"$5.10^5$", int(1e6): r"$1.10^6$", int(5e6): r"$5.10^6$", int(1e7): r"$1.10^7$"}


def count_label(counts):
    return COUNT_LABELS.get(int(counts), f"{counts:.0e}")


def show_images(images, titles, vmin=None, vmax=None, size=4):
    fig, ax = plt.subplots(1, len(images), figsize=(size * len(images), size))
    for a, img, title in zip(np.atleast_1d(ax), images, titles):
        a.imshow(img, cmap="gray", vmin=vmin, vmax=vmax)
        a.set_title(title)
        a.axis("off")
    plt.tight_layout()
    plt.show()


def plot_metric(results, metric, title=None, ylabel=None, mark_best=True, legend_loc="best"):
    """Curve of ``metric`` ("rmse", "ssim", "loglike") vs. iteration for several ReconResults.

    The dot on each curve marks the iteration with the lowest RMSE.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    for r in results:
        values = getattr(r, metric)
        line, = ax.plot(np.arange(1, len(values) + 1), values, lw=2,
                        label=f"{r.method} | ●: i = {r.best_iter}" if mark_best and r.best_iter else r.method)
        if mark_best and r.best_iter:
            ax.scatter(r.best_iter, values[r.best_iter - 1], s=55, color=line.get_color(), zorder=5)
    ax.set_title(title or metric.upper())
    ax.set_xlabel("Số vòng lặp")
    ax.set_ylabel(ylabel or metric.upper())
    ax.grid(True)
    ax.legend(loc=legend_loc, fontsize=9)
    if mark_best:
        _best_note(ax)
    plt.show()


def _best_note(ax):
    handle = Line2D([0], [0], marker="o", linestyle="None", markerfacecolor="black",
                    markeredgecolor="black", markersize=7)
    ax.legend_.set_zorder(10)
    ax.add_artist(ax.legend_)
    ax.legend([handle], ["Vòng lặp có RMSE nhỏ nhất"], loc="upper center",
              bbox_to_anchor=(0.5, -0.15), frameon=False, fontsize=9)
    plt.subplots_adjust(bottom=0.25)


def plot_line_profiles(reference, images, labels, half_width=0, title="Profile tại hàng trung tâm",
                       normalize=True):
    """``normalize=True``: each profile is min-max scaled on its own (compares shapes).
    ``normalize=False``: raw intensities on the phantom scale (compares activity recovery)."""
    plt.figure(figsize=(8, 5))
    plt.plot(line_profile(reference, half_width=half_width, normalize=normalize), lw=2, label="Phantom")
    for img, label in zip(images, labels):
        plt.plot(line_profile(img, half_width=half_width, normalize=normalize), lw=2, label=label)
    plt.title(title)
    plt.xlabel("Pixel")
    plt.ylabel("Cường độ chuẩn hóa" if normalize else "Cường độ (thang phantom)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_circular_profiles(reference, images, labels, normalize=True):
    """Profile along the ring through the NEMA sphere centres, plus its position."""
    radius = nema_ring_radius_px(reference)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [2, 1]})
    for img, label in [(reference, "Phantom"), *zip(images, labels)]:
        angle, p = circular_profile(img, radius, normalize=normalize)
        ax[0].plot(angle, p, lw=2, label=label)
    ax[0].set_title("Profile đi qua tâm các quả cầu")
    ax[0].set_xlabel("Góc (°)")
    ax[0].set_ylabel("Cường độ chuẩn hóa" if normalize else "Cường độ (thang phantom)")
    ax[0].set_xlim(0, 360)
    ax[0].grid(True)
    ax[0].legend()

    x, y, _ = circle_coordinates(reference.shape, radius)
    ax[1].imshow(reference, cmap="gray", vmin=0, vmax=1)
    ax[1].plot(x, y, "r-", lw=1.5)
    ax[1].set_title("Vị trí profile")
    ax[1].axis("off")
    plt.tight_layout()
    plt.show()


def plot_count_survey(survey, method, metrics=("rmse", "ssim"), suptitle=None):
    """``survey`` maps counts -> {method: ReconResult}. One panel per metric."""
    titles = {"rmse": "RMSE", "ssim": "SSIM", "loglike": "Log-Likelihood"}
    fig, ax = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4))
    for counts in sorted(survey):
        r = survey[counts][method]
        color = None
        for a, m in zip(ax, metrics):
            values = getattr(r, m)
            line, = a.plot(np.arange(1, len(values) + 1), values, lw=2, color=color,
                           label=f"{count_label(counts)} | ●: i = {r.best_iter}" if m == "rmse" else count_label(counts))
            color = line.get_color()
            if m == "rmse":
                a.scatter(r.best_iter, values[r.best_iter - 1], s=50, color=color, zorder=5)
    for a, m in zip(ax, metrics):
        a.set_title(titles[m])
        a.set_xlabel("Số vòng lặp")
        a.set_ylabel(titles[m])
        a.grid(True)
        a.legend(fontsize=8)
    fig.suptitle(suptitle or f"Khảo sát {method} theo mức số đếm", fontsize=14)
    plt.tight_layout()
    plt.show()
