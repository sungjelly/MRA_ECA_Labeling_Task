"""Render the traced tissue and scale profile for one axial scan."""

from pathlib import Path

import numpy as np

from scripts.diagnostics.slice_boundary_maps.build_maps import draw_outline
from matplotlib.figure import Figure


REFERENCE = "#007a70"
OUTLINE = "#56c9ec"
CENTROID = "#ffcf58"
PROFILE = "#355d8a"
FRAME_EDGE = "#9b432d"
INK = "#172e43"


def render_head_outline_review(
    path: Path,
    case: str,
    volume: np.ndarray,
    outlines: np.ndarray,
    centers: np.ndarray,
    reference_indices: tuple[int, ...],
    scale_radius_px: float,
) -> None:
    """Save representative axial contours and the radius of every traced slice."""
    first_reference, last_reference = reference_indices[0], reference_indices[-1]
    middle_reference = reference_indices[len(reference_indices) // 2]
    examples = sorted({0, len(volume) // 2, first_reference, middle_reference, last_reference, len(volume) - 1})
    height, width = volume.shape[1:]
    lower, upper = np.percentile(volume[::2, ::4, ::4], (32, 99.5))
    edge_touches = (
        outlines[:, 0, :].any(axis=1) | outlines[:, -1, :].any(axis=1)
        | outlines[:, :, 0].any(axis=1) | outlines[:, :, -1].any(axis=1)
    )

    figure = Figure(figsize=(12, 6.8), layout="constrained", facecolor="white")
    figure.suptitle(f"{case}   Tissue outlines and head scale", color=INK, fontsize=18, fontweight="bold")
    grid = figure.add_gridspec(2, len(examples), height_ratios=(1.7, 1))
    for column, index in enumerate(examples):
        panel = figure.add_subplot(grid[0, column])
        reference = index in reference_indices
        panel.imshow(volume[index], cmap="gray", vmin=lower, vmax=upper, interpolation="nearest")
        draw_outline(panel, outlines[index], "#53efc5" if reference else OUTLINE, width=1.25)
        y, x = centers[index]
        panel.plot(x, y, "+", color=CENTROID, markersize=9, markeredgewidth=1.6)
        panel.set(xlim=(-1, width), ylim=(height, -1))
        panel.set_axis_off()
        title = f"Slice {index}"
        if reference:
            title += "  ·  Calibration"
        panel.set_title(title, loc="left", color=REFERENCE if reference else INK,
                        fontsize=10, fontweight="bold", pad=7)

    profile = figure.add_subplot(grid[1, :])
    indices = np.arange(len(volume))
    slice_radii = np.sqrt(outlines.sum(axis=(1, 2)) / np.pi)
    profile.plot(indices, slice_radii, color=PROFILE, linewidth=1.6, marker=".", markersize=3,
                 label="Slice outline radius")
    profile.axvspan(first_reference - 0.5, last_reference + 0.5, alpha=0.13,
                    color=REFERENCE, label="Calibration slices")
    profile.axhline(scale_radius_px, color=REFERENCE, linestyle="--", linewidth=1.25,
                    label=f"Reference radius  {scale_radius_px:.1f} px")
    if edge_touches.any():
        profile.scatter(indices[edge_touches], slice_radii[edge_touches], marker="x",
                        s=23, linewidths=1.15, color=FRAME_EDGE, zorder=3, label="Outline reaches image edge")
    profile.set(xlim=(-0.5, len(volume) - 0.5), xlabel="Slice index", ylabel="Area-equivalent radius (px)")
    profile.set_title("Axial outline profile  ·  crosses on images mark tissue centroids",
                      loc="left", color=INK, fontsize=10, fontweight="bold")
    profile.grid(axis="y", alpha=0.2)
    profile.spines[["top", "right"]].set_visible(False)
    profile.legend(loc="upper left", bbox_to_anchor=(0, -0.29), ncol=4, frameon=False,
                   fontsize=9, borderaxespad=0)
    figure.savefig(path, dpi=160)
