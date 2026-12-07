"""Render the final ECA candidate mask and its vessel group IDs in 3D."""

from pathlib import Path

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy import ndimage
from skimage.measure import marching_cubes


SLICE_STRETCH = 4
INK = "#172e43"
MUTED = "#506578"
CONTEXT = "#a2b2c1"
PALETTE = ("#146db2", "#008669", "#d25525", "#8a54a2", "#a78312")


def _surface(labels, group, bounds):
    mask = np.pad(labels[bounds] == group, 1)
    vertices, faces, _, _ = marching_cubes(mask, level=0.5, allow_degenerate=False)
    vertices += np.array([axis.start - 1 for axis in bounds])
    xyz = vertices[:, ::-1]
    xyz[:, 2] *= SLICE_STRETCH
    return xyz[faces]


def _surface_colors(triangles, color, alpha):
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    light = np.array([-0.5, -0.6, 0.62])
    light /= np.linalg.norm(light)
    shade = 0.74 + 0.26 * np.abs(normals @ light)
    rgba = np.empty((len(triangles), 4))
    rgba[:, :3] = shade[:, None] * to_rgb(color)
    rgba[:, 3] = alpha
    return rgba


def render_eca_submission(
    path: Path, group_labels: np.ndarray, expanded_labels: np.ndarray,
    scores: dict[int, float], growth_pct: float,
) -> None:
    """Save orthographic views of the exact voxel-derived segmentation surfaces."""
    if group_labels.ndim != 3 or group_labels.shape != expanded_labels.shape:
        raise ValueError("Expected matching (slice, y, x) vessel label volumes.")
    base_objects = ndimage.find_objects(group_labels)
    expanded_objects = ndimage.find_objects(expanded_labels)
    selected = sorted(scores)
    present = [group for group, bounds in enumerate(expanded_objects, 1) if bounds is not None]
    if not selected or present != selected:
        raise ValueError("Expected one score for each group present in the expanded mask.")

    colors = {group: PALETTE[index % len(PALETTE)] for index, group in enumerate(selected)}
    surfaces = []
    face_colors = []
    for group, bounds in enumerate(base_objects, 1):
        if bounds is not None and group not in scores:
            triangles = _surface(group_labels, group, bounds)
            surfaces.append(triangles)
            face_colors.append(_surface_colors(triangles, CONTEXT, 0.45))
    for group in selected:
        triangles = _surface(expanded_labels, group, expanded_objects[group - 1])
        surfaces.append(triangles)
        face_colors.append(_surface_colors(triangles, colors[group], 1))
    triangles = np.concatenate(surfaces)
    face_colors = np.concatenate(face_colors)
    low, high = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
    padding = 0.07 * (high - low)
    low, high = low - padding, high + padding

    figure = Figure(figsize=(12.4, 7.3), facecolor="white")
    figure.subplots_adjust(left=0.05, right=0.95, bottom=0.15, top=0.83, wspace=0.03)
    figure.text(0.06, 0.935, "709850  ·  3D ECA candidate mask",
                color=INK, fontsize=25, fontweight="bold")
    figure.text(0.06, 0.881, f"Selected groups after calibrated {growth_pct:g}% diameter widening",
                color=MUTED, fontsize=12)
    for index, (azimuth, title) in enumerate(((-90, "Along image y"), (-148, "Oblique view")), 1):
        axis = figure.add_subplot(1, 2, index, projection="3d", proj_type="ortho")
        mesh = Poly3DCollection(triangles, facecolors=face_colors, linewidths=0, antialiased=False)
        axis.add_collection3d(mesh)
        axis.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]))
        axis.set_box_aspect(high - low, zoom=1.16)
        axis.view_init(elev=4, azim=azimuth)
        axis.set_axis_off()
        axis.text2D(0.03, 0.97, title, transform=axis.transAxes,
                    color=INK, fontsize=13, fontweight="bold", va="top")
        axis.annotate("", xy=(0.91, 0.89), xytext=(0.91, 0.74), xycoords="axes fraction",
                      arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 1.2})
        axis.text2D(0.91, 0.91, "Headward", transform=axis.transAxes,
                    color=MUTED, ha="center", va="bottom", fontsize=9)

    handles = [
        Line2D([], [], marker="o", markersize=8, color=colors[group], linestyle="none",
               label=f"Group {group}  ·  mean {scores[group]:.4f}")
        for group in selected
    ]
    handles.append(Line2D([], [], marker="o", markersize=8, color=CONTEXT, linestyle="none",
                          label="Unselected vessel groups"))
    figure.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 0.111), ncol=len(handles),
                  frameon=False, labelcolor=INK, fontsize=10, columnspacing=2)
    figure.text(0.5, 0.052, f"Normalized means in head-radius units   ·   Slice axis stretched {SLICE_STRETCH}× for display",
                ha="center", color=MUTED, fontsize=9)
    figure.savefig(path, dpi=170)
