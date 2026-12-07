"""Plot the scan landmarks and thresholds used by the binary baseline."""

from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


CASE_COLORS = ("#0b747b", "#a34d19", "#554a9b", "#237240")
LANDMARK_COLORS = {"background": "#526574", "tissue": "#285b9b", "bright": "#735099"}
TISSUE_BAND_COLOR = "#e7edf5"
GROW_STYLE = "--"
SEED_STYLE = "-."


def _histogram(ax, values, edges, color, label=None):
    counts, _ = np.histogram(values, bins=edges)
    percent = 100 * counts / values.size
    ax.stairs(percent, edges, color=color, linewidth=1.2, label=label)
    ax.set_yscale("log")
    ax.set_ylabel("Voxels per bin (%)")


def _raw_panel(ax, case, color):
    values = case["raw_sample"]
    landmarks = case["landmarks"]
    thresholds = case["cutoffs"]
    lower, upper = np.percentile(values, [0.01, 99.995])
    lower = min(lower, landmarks["background"])
    upper = max(upper, landmarks["bright"], thresholds["seed_intensity_raw"])
    tissue = landmarks["tissue"]
    sigma = landmarks["tissue_sigma"]
    ax.axvspan(tissue - sigma, tissue + sigma, color=TISSUE_BAND_COLOR)
    _histogram(ax, values, np.linspace(lower, upper, 501), color)
    for name, landmark_color in LANDMARK_COLORS.items():
        ax.axvline(landmarks[name], color=landmark_color, linestyle=":", linewidth=1.4)
    ax.axvline(thresholds["grow_intensity_raw"], color="#222222", linestyle=GROW_STYLE)
    ax.axvline(thresholds["seed_intensity_raw"], color="#222222", linestyle=SEED_STYLE)
    ax.set_title(f"{case['case_id']} raw intensity", loc="left", weight="bold")
    ax.set_xlabel("Raw intensity (arbitrary units)")
    ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 3))


def _normalized_panel(ax, diagnostics, colors):
    minimum = min(float(np.percentile(case["normalized_sample"], 0.01)) for case in diagnostics)
    maximum = max(
        max(float(np.percentile(case["normalized_sample"], 99.995)), case["cutoffs"]["seed_intensity_normalized"])
        for case in diagnostics
    )
    edges = np.linspace(min(minimum, -0.03), max(maximum, 2.03), 501)
    for value, color in zip((0, 1, 2), LANDMARK_COLORS.values(), strict=True):
        ax.axvline(value, color=color, linestyle=":", linewidth=1.4)
    for case, color in zip(diagnostics, colors, strict=True):
        _histogram(ax, case["normalized_sample"], edges, color, case["case_id"])
        ax.axvline(case["cutoffs"]["grow_intensity_normalized"], color=color, linestyle=GROW_STYLE)
        ax.axvline(case["cutoffs"]["seed_intensity_normalized"], color=color, linestyle=SEED_STYLE)
    ax.set_title("Normalized intensity, common bins", loc="left", weight="bold")
    ax.set_xlabel("Normalized intensity")
    ax.legend(loc="upper right", frameon=False)


def _contrast_panel(ax, diagnostics, colors):
    for case, color in zip(diagnostics, colors, strict=True):
        values = np.sort(case["tissue_contrast"])
        # Show the upper half of the empirical distribution, including the cutoff tail.
        ranks = np.unique(np.concatenate((
            np.linspace(values.size // 2, values.size - 1, 600, dtype=int),
            np.arange(max(values.size // 2, values.size - 100), values.size),
        )))
        ax.step(values[ranks], 100 * (values.size - ranks) / values.size, where="pre", color=color)
        ax.axvline(case["cutoffs"]["grow_contrast"], color=color, linestyle=GROW_STYLE)
        ax.axvline(case["cutoffs"]["seed_contrast"], color=color, linestyle=SEED_STYLE)
    ax.set_yscale("log")
    ax.set_ylim(0.05, 60)
    ax.set_title("Local contrast in the tissue reference band", loc="left", weight="bold")
    ax.set_xlabel("Local contrast ÷ (bright landmark − tissue mode)")
    ax.set_ylabel("Reference voxels at or above (%)")


def write_diagnostics(output_path: Path, diagnostics: list[dict]) -> None:
    """Save raw and normalized histograms and the tissue reference contrast tails."""
    if not diagnostics:
        raise ValueError("At least one case is required for the diagnostics figure.")

    colors = [CASE_COLORS[index % len(CASE_COLORS)] for index in range(len(diagnostics))]
    raw_rows = (len(diagnostics) + 1) // 2
    figure = Figure(figsize=(12, 3.4 * (raw_rows + 1) + 0.9), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(raw_rows + 1, 2, squeeze=False).ravel()
    for ax, case, color in zip(axes[:len(diagnostics)], diagnostics, colors, strict=True):
        _raw_panel(ax, case, color)
    for ax in axes[len(diagnostics):-2]:
        ax.set_axis_off()
    _normalized_panel(axes[-2], diagnostics, colors)
    _contrast_panel(axes[-1], diagnostics, colors)
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", color="#dedede", alpha=0.55, linewidth=0.55)
        ax.set_axisbelow(True)

    title = "MRA intensity landmarks and propagation thresholds"
    markers = [
        Line2D([0], [0], color=LANDMARK_COLORS["background"], linestyle=":", label="Background mode"),
        Line2D([0], [0], color=LANDMARK_COLORS["tissue"], linestyle=":", label="Tissue mode"),
        Patch(color=TISSUE_BAND_COLOR, label="Tissue reference band"),
        Line2D([0], [0], color=LANDMARK_COLORS["bright"], linestyle=":", label="Bright landmark"),
        Line2D([0], [0], color="#222222", linestyle=GROW_STYLE, label="Growth cutoff"),
        Line2D([0], [0], color="#222222", linestyle=SEED_STYLE, label="Seed cutoff"),
    ]
    figure.suptitle(title, fontsize=16, weight="bold")
    figure.legend(handles=markers, loc="outside lower center", ncols=6, frameon=False, fontsize=9)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, facecolor="white")
