"""Show TopBrain assignments for complete native vessel components."""

from pathlib import Path
from textwrap import fill

import numpy as np
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from scripts.viewers.render_direct_topbrain_eca import _encode_points


def _project_components(volume, coordinates, component_index):
    """Keep the brightest segmented voxel's component on each axial ray."""
    height, width = volume.shape[1:]
    ray = np.ravel_multi_index(coordinates[:, 1:].T, (height, width))
    intensity = volume[tuple(coordinates.T)].astype(np.float64)
    intensity[~np.isfinite(intensity)] = -np.inf
    order = np.lexsort((component_index, -intensity, ray))
    _, first = np.unique(ray[order], return_index=True)
    front = order[first]
    projection = np.zeros((height, width), dtype=np.int32)
    projection.ravel()[ray[front]] = component_index[front]
    return projection


def _annotate_components(axis, projection, coordinates, component_index, rows, styles):
    """Place a native group and component ID near each projected vessel."""
    height, width = projection.shape
    unit = min(height, width) / 600
    angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    offsets = (np.array([28, 48, 70, 96, 125])[:, None, None] * directions * unit).reshape(-1, 2)
    placed = []
    for index, (row, (_, color)) in enumerate(zip(rows, styles, strict=True), 1):
        visible = np.argwhere(projection == index)
        vessel = visible if len(visible) else coordinates[component_index == index, 1:]
        center = np.median(vessel, axis=0)
        anchor = vessel[np.argmin(np.sum((vessel - center) ** 2, axis=1))][::-1]
        positions = np.clip(anchor + offsets, (26 * unit, 12 * unit),
                            (width - 26 * unit, height - 12 * unit))
        label = f"{row['group']}.{row['component']}"
        occupied = np.asarray(placed).reshape(-1, 2)
        overlap = np.all(np.abs(positions[:, None] - occupied) < (42 * unit, 22 * unit), axis=2).sum(axis=1)
        on_vessel = projection[positions[:, 1].astype(int), positions[:, 0].astype(int)] != 0
        rank = np.linalg.norm(positions - anchor, axis=1) + unit * (500 * overlap + 35 * on_vessel)
        location = positions[np.argmin(rank)]
        placed.append(location)
        axis.plot((anchor[0], location[0]), (anchor[1], location[1]), color=color, linewidth=1.05, zorder=2.5)
        axis.text(*location, label, ha="center", va="center", color="white", fontsize=8, weight="bold",
                  bbox={"boxstyle": "round,pad=0.23", "fc": "#142437", "ec": color, "lw": 1.0})


def render_component_labels(path, case, volume, coordinates, component_index, rows, styles):
    """Write a numbered axial MIP and a component assignment index."""
    projection = _project_components(volume, coordinates, component_index)
    axial = volume.max(axis=0)
    finite = axial[np.isfinite(axial)]
    low, high = np.percentile(finite, (2, 99.6)) if finite.size else (0, 1)
    if low >= high:
        high = low + 1

    height_inches = max(8.1, 2.0 + 0.31 * len(rows))
    figure = Figure(figsize=(13.4, height_inches), dpi=160, facecolor="#f4f7fa")
    axis = figure.add_axes((0.048, 0.105, 0.51, 0.705))
    table = figure.add_axes((0.59, 0.105, 0.37, 0.705))
    colors = np.asarray([(0, 0, 0, 0), *(to_rgba(color, 0.86) for _, color in styles)])
    axis.imshow(axial, cmap="gray", vmin=low, vmax=high, interpolation="nearest")
    axis.imshow(colors[projection], interpolation="nearest")
    _annotate_components(axis, projection, coordinates, component_index, rows, styles)
    axis.text(0, 1.03, "Native axial maximum-intensity projection", transform=axis.transAxes,
              fontsize=12, weight="bold", color="#23354b")
    axis.set_axis_off()

    table.set(xlim=(0, 1), ylim=(0, max(len(rows) + 1.5, 13)))
    table.invert_yaxis()
    table.set_axis_off()
    table.text(0, 1.03, "Component assignments", transform=table.transAxes,
               fontsize=12, weight="bold", color="#23354b")
    for x, label in ((0.09, "Component ID"), (0.34, "Assignment"), (0.78, "Vote status")):
        table.text(x, 0.40, label, fontsize=9, weight="bold", color="#42556d", va="center")
    for index, (row, (_, color)) in enumerate(zip(rows, styles, strict=True), 1):
        if index % 2:
            table.axhspan(index - 0.43, index + 0.43, color="#e9eff5", linewidth=0)
        table.scatter(0.037, index, marker="s", s=40, color=color, edgecolors="#354658", linewidths=0.35)
        table.text(0.09, index, f"{row['group']}.{row['component']}", fontsize=9, va="center", color="#20364f")
        table.text(0.34, index, str(row["assignment"]), fontsize=9, va="center", color="#20364f")
        status = str(row["status"]).replace("_", " ").capitalize()
        table.text(0.78, index, status, fontsize=8.3, va="center", color="#42556d")

    figure.text(0.047, 0.95, f"Case {case}  ·  TopBrain component labels", va="top", fontsize=24,
                weight="bold", color="#16283a")
    figure.text(0.048, 0.899, f"{len(rows)} whole native vessel components", va="top", fontsize=12,
                color="#42556d")
    figure.text(0.047, 0.047, "Each ray shows the color of its brightest segmented voxel.",
                fontsize=9, color="#42556d")
    figure.savefig(path, dpi=figure.dpi, facecolor=figure.get_facecolor())


def write_component_viewer(path, case, shape, spacing, coordinates, component_index, rows, styles):
    """Write an offline rotating point view with one toggle per component."""
    from scripts.viewers.render_direct_topbrain_eca import write_points_html

    layers = []
    for index, (name, color) in enumerate(styles, 1):
        points = coordinates[component_index == index]
        layers.append({"name": name, "color": color, "visible": True, "radius": 2,
                       "count": len(points), "points": _encode_points(points)})
    bounds = [coordinates.min(axis=0).tolist(), coordinates.max(axis=0).tolist()]
    summary = f"{len(rows)} components · {len(coordinates):,} segmented voxels · Native z, y, x axes"
    write_points_html(Path(path), {"case": str(case), "shape": tuple(shape), "spacing": list(spacing),
                                  "bounds": bounds, "layers": layers, "atlasSamples": False,
                                  "title": f"Case {case} · TopBrain component labels", "summary": summary})


def render_vote_distribution(path, case, rows, names, counts):
    """Plot the independent fraction above three votes for each component and label."""
    counts = np.asarray(counts)
    sizes = np.array([row["voxels"] for row in rows])
    if counts.shape != (len(rows), len(names)) or np.any(sizes <= 0):
        raise ValueError("Vote counts and component sizes must match the component and label lists.")
    if counts.dtype.kind not in "iu" or np.any(counts < 0) or np.any(counts > sizes[:, None]):
        raise ValueError("Each vote count must be a nonnegative integer within its component size.")
    visible = [i for i, name in enumerate(names) if name == "No label >3" or counts[:, i].any()]
    figure = Figure(figsize=(max(8.7, 3.8 + 0.76 * len(visible)), max(5.6, 2.25 + 0.30 * len(rows))),
                    dpi=160, facecolor="#f4f7fa")
    figure.text(0.044, 0.952, f"Case {case}  ·  TopBrain votes by component", va="top", fontsize=21,
                weight="bold", color="#16283a")
    figure.text(0.045, 0.888, "Share of component voxels with more than three votes for each label",
                va="top", fontsize=11, color="#42556d")
    figure.text(0.045, 0.044, "Left and right are pooled. Percentages use the full component and can overlap.",
                fontsize=9, color="#42556d")

    if visible:
        fractions = counts[:, visible] / sizes[:, None]
        shades = colormaps["Blues"](fractions)
        labels = [names[i] for i in visible]
        for column, label in enumerate(labels):
            if label == "No label >3":
                shades[:, column] = colormaps["Greys"](fractions[:, column])
        axis = figure.add_axes((0.19, 0.13, 0.695, 0.635))
        axis.imshow(shades, aspect="auto", interpolation="nearest")
        axis.set_xticks(range(len(labels)), labels=[fill("ECA trunk" if label == "ECA" else label, 13)
                                                    for label in labels], fontsize=9)
        axis.xaxis.tick_top()
        axis.set_yticks(range(len(rows)), labels=[f"{row['group']}.{row['component']}    {size:,} voxels"
                                                  for row, size in zip(rows, sizes, strict=True)], fontsize=9)
        axis.tick_params(length=0, pad=6, colors="#20364f")
        axis.set_xticks(np.arange(len(labels) + 1) - 0.5, minor=True)
        axis.set_yticks(np.arange(len(rows) + 1) - 0.5, minor=True)
        axis.tick_params(which="minor", length=0)
        axis.grid(which="minor", color="#dbe4ed", linewidth=0.7)
        for spine in axis.spines.values():
            spine.set_visible(False)
        for (row, column), fraction in np.ndenumerate(fractions):
            percent = "<0.1%" if 0 < fraction < 0.001 else f"{fraction:.1%}"
            shade = shades[row, column, :3]
            luminance = shade @ (0.2126, 0.7152, 0.0722)
            axis.text(column, row, percent, ha="center", va="center", fontsize=8.3,
                      color="#15283c" if luminance > 0.5 else "#ffffff")
        scale = figure.add_axes((0.91, 0.25, 0.013, 0.37))
        legend = figure.colorbar(ScalarMappable(cmap="Blues"), cax=scale,
                                 ticks=(0, 0.25, 0.5, 0.75, 1), format=PercentFormatter(1, decimals=0))
        legend.ax.tick_params(labelsize=8, length=2, colors="#42556d")
        legend.outline.set_visible(False)
    else:
        figure.text(0.05, 0.70, "All component support stayed at three votes or below.", fontsize=12,
                    color="#20364f")
    figure.savefig(path, dpi=figure.dpi, facecolor=figure.get_facecolor())
