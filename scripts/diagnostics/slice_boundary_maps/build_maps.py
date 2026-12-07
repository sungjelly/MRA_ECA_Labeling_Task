"""Map both axial ends of the supplied TOF MRA samples."""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy import ndimage

from scripts.diagnostics.slice_boundary_maps.tissue_outline import outer_tissue_mask
from scripts.project_paths import DATA_DIR, OUTPUT_DIR, ROOT


ANNOTATIONS = Path(__file__).with_name("anatomy.json")
MAP_OUTPUT_DIR = ROOT / "outputs" / "slice boundary maps"
NEIGHBORS = np.ones((3, 3), dtype=bool)
TRACE_DEPTH = 6
COLORS = {"first": "#6ee6ee", "last": "#ffcb72"}
BACKGROUND = "#121922"
PAPER = "#f0f4fa"
REFERENCE = "#f695cd"


@dataclass
class Contact:
    identifier: str
    group: int | None
    center: tuple[int, int, int]
    patch: np.ndarray | None
    track: list[tuple[int, int, int]]
    anatomy: str
    confidence: str
    expected_flow: str
    eca_overlap: int | None
    evidence: str


def closest_to_centroid(mask):
    points = np.argwhere(mask)
    distances = np.sum((points - points.mean(axis=0)) ** 2, axis=1)
    return tuple(map(int, points[distances.argmin()]))


def track_contact(labels, group, center, patch, inward):
    """Follow the same group's strongest adjacent patch on each inward plane."""
    z, _, _ = center
    stop = z + inward * TRACE_DEPTH
    slab = labels[min(z, stop) : max(z, stop) + 1]
    group_bounds = ndimage.find_objects(np.any(slab == group, axis=0), max_label=1)[0]
    y_offset, x_offset = (axis.start for axis in group_bounds)
    previous = patch[group_bounds]
    track = [center]
    for depth in range(1, TRACE_DEPTH + 1):
        next_z = z + inward * depth
        components, _ = ndimage.label(labels[next_z][group_bounds] == group, NEIGHBORS)
        adjacent = ndimage.binary_dilation(previous, structure=NEIGHBORS)
        overlaps = np.bincount(components[adjacent])
        if len(overlaps) <= 1:
            break
        overlaps[0] = 0
        previous = components == overlaps.argmax()
        y, x = closest_to_centroid(previous)
        track.append((next_z, y + y_offset, x + x_offset))
    return track


def boundary_contacts(labels, rows, annotation, side, z, reference):
    plane = labels[z]
    inward = 1 if side == "first" else -1
    components_by_group = {}
    seen = set()
    contacts = []
    for row in rows:
        group, y, x, size = (int(row[key]) for key in ("group", "y", "x", "patch_voxels"))
        if int(row["slice"]) != z or not (0 <= y < plane.shape[0] and 0 <= x < plane.shape[1]):
            raise ValueError(f"Contact CSV points outside {side} face: {row}")
        if group not in components_by_group:
            components_by_group[group], _ = ndimage.label(plane == group, NEIGHBORS)
        components = components_by_group[group]
        patch_id = int(components[y, x])
        patch = components == patch_id
        if not patch_id or (group, patch_id) in seen or patch.sum() != size:
            raise ValueError(f"Contact CSV disagrees with the saved group labels: {row}")
        if closest_to_centroid(patch) != (y, x):
            raise ValueError(f"Contact CSV point differs from its patch representative: {row}")
        seen.add((group, patch_id))

        overrides = annotation[side].get("overrides", {})
        anatomy, confidence, antegrade = overrides.get(
            f"{group}:{y}:{x}", annotation["groups"][str(group)]
        )
        expected = {"first": "entry", "last": "exit"}[side] if antegrade else "undetermined"
        center = (z, y, x)
        overlap = int(np.count_nonzero(patch & reference)) if reference is not None else None
        contacts.append(Contact(
            f"{side[0].upper()}{len(contacts) + 1:02}", group, center, patch,
            track_contact(labels, group, center, patch, inward),
            anatomy, confidence, expected, overlap, "Final vessel segmentation",
        ))
    if sum(int(contact.patch.sum()) for contact in contacts) != np.count_nonzero(plane):
        raise ValueError(f"Contact CSV does not cover the entire segmented {side} face.")

    for number, candidate in enumerate(annotation[side].get("raw_candidates", []), 1):
        y, x = candidate["y"], candidate["x"]
        if plane[y, x] != 0:
            raise ValueError(f"Reviewed raw contact R{number:02} is present in the segmentation.")
        contacts.append(Contact(
            f"R{number:02}", None, (z, y, x), None, [], candidate["anatomy"],
            "unresolved", "undetermined", None, candidate["evidence"],
        ))
    return contacts


def draw_outline(ax, mask, color, *, width=1.0, style="solid", alpha=1.0):
    if not mask.any():
        return
    bounds = ndimage.find_objects(mask, max_label=1)[0]
    y, x = bounds
    padded = np.pad(mask[bounds], 1)
    ax.contour(
        np.arange(x.start - 1, x.stop + 1), np.arange(y.start - 1, y.stop + 1),
        padded, levels=[0.5], colors=[color], linewidths=width, linestyles=style, alpha=alpha,
    )


def place_contact_labels(ax, contacts, color, extent):
    left, right, top, bottom = extent
    midpoint = (left + right) / 2
    for image_left in (True, False):
        column = sorted((contact for contact in contacts if (contact.center[2] < midpoint) == image_left),
                        key=lambda contact: (contact.center[1], contact.center[2]))
        if not column:
            continue
        x_label = left - 14 if image_left else right + 14
        # Preserve spacing for crowded patches while staying near the source rows.
        y_labels = np.array([contact.center[1] for contact in column], dtype=float)
        minimum_gap = 31
        y_labels[0] = max(y_labels[0], top + 14)
        for i in range(1, len(column)):
            y_labels[i] = max(y_labels[i], y_labels[i - 1] + minimum_gap)
        y_labels[-1] = min(y_labels[-1], bottom - 14)
        for i in range(len(column) - 2, -1, -1):
            y_labels[i] = min(y_labels[i], y_labels[i + 1] - minimum_gap)

        for contact, label_y in zip(column, y_labels, strict=True):
            _, y, x = contact.center
            estimate = {"entry": " IN", "exit": " OUT", "undetermined": ""}[contact.expected_flow]
            ink = color if contact.group is not None else PAPER
            ax.annotate(
                contact.identifier + estimate, xy=(x, y), xytext=(x_label, label_y),
                ha="right" if image_left else "left", va="center", size=9, weight="bold",
                color=ink, annotation_clip=False, zorder=6,
                arrowprops={"arrowstyle": "-", "color": ink, "alpha": 0.58, "lw": 0.75,
                            "shrinkA": 4, "shrinkB": 4},
            )


def write_map(path, case, side, z, plane, outline, reference, contacts, details, window):
    figure, axes = plt.subplots(1, 2, figsize=(15.2, 9.2), gridspec_kw={"width_ratios": [1, 1.24]})
    figure.patch.set_facecolor(BACKGROUND)
    figure.subplots_adjust(left=0.05, right=0.955, bottom=0.125, top=0.81, wspace=0.09)
    height, width = plane.shape
    extent = (0, width - 1, 0, height - 1)
    color = COLORS[side]
    face = "Inferior boundary" if side == "first" else "Superior boundary"
    for ax, title in zip(axes, ("Anatomical landmarks", "Vessel contacts and inward tracks"), strict=True):
        ax.set_facecolor(BACKGROUND)
        ax.imshow(plane, cmap="gray", vmin=window[0], vmax=window[1], origin="upper", interpolation="nearest")
        draw_outline(ax, outline, PAPER, width=0.9, alpha=0.78)
        ax.set_ylim(height + 2, -3)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=PAPER, pad=12)
    axes[0].set_xlim(-3, width + 2)
    axes[1].set_xlim(-104, width + 112)

    for label, y, x, label_x, label_y in details["landmarks"]:
        axes[0].annotate(
            label, xy=(x, y), xytext=(label_x, label_y), ha="center", va="center", fontsize=9,
            color=PAPER, bbox={"boxstyle": "round,pad=0.3", "fc": BACKGROUND, "ec": "none", "alpha": 0.94},
            arrowprops={"arrowstyle": "-", "color": PAPER, "lw": 0.85},
        )
    for contact in contacts:
        _, y, x = contact.center
        if contact.patch is None:
            axes[1].plot(x, y, marker="D", mfc="none", mec=PAPER, ms=7, mew=1.2, zorder=5)
            continue
        draw_outline(axes[1], contact.patch, color, width=1.25)
        if len(contact.track) > 1:
            _, ys, xs = np.array(contact.track).T
            axes[1].plot(xs, ys, color=color, linestyle=":", linewidth=1.4, zorder=4)
            axes[1].plot(xs[-1], ys[-1], marker=".", color=color, ms=4, zorder=4)
        axes[1].plot(x, y, marker="+", color=color, ms=6, mew=1.0, zorder=5)
    if reference is not None:
        draw_outline(axes[1], reference, REFERENCE, width=1.5, style="dashed")
    place_contact_labels(axes[1], contacts, color, extent)

    figure.text(0.05, 0.939, f"{case}  /  Slice {z}", weight="bold", fontsize=29, color=PAPER)
    figure.text(0.05, 0.892, f"{face}  ·  {details['level']}", fontsize=15, color=color)
    figure.text(0.05, 0.855, "Anterior at top  ·  Posterior at bottom  ·  Image left/right", fontsize=10,
                color="#aebed0")

    handles = [
        Line2D([0], [0], color=PAPER, lw=0.9, label="Outer tissue outline"),
        Line2D([0], [0], color=color, marker="+", lw=1.25, label="Segmented contact"),
        Line2D([0], [0], color=color, linestyle=":", lw=1.4, label="Track into stack"),
    ]
    if reference is not None:
        handles.append(Line2D([0], [0], color=REFERENCE, linestyle="--", label="Supplied ECA mask"))
    if any(contact.patch is None for contact in contacts):
        handles.append(Line2D([0], [0], color=PAPER, marker="D", mfc="none", linestyle="none",
                              label="Raw-image candidate"))
    figure.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.044, 0.057),
                  frameon=False, ncol=len(handles), labelcolor=PAPER, fontsize=10)
    figure.text(0.05, 0.035,
                "IN / OUT mark expected antegrade entry / exit for likely carotid and vertebral contacts. "
                "Tracks are projected onto the end slice.",
                fontsize=9, color="#aebed0")
    figure.savefig(path, dpi=165, facecolor=BACKGROUND)
    plt.close(figure)


def write_tables(folder, contact_rows, track_rows):
    fields = [
        "case", "contact_id", "side", "slice", "y", "x", "group", "patch_voxels",
        "track_depth_slices", "anatomy", "identity_confidence", "expected_antegrade_flow",
        "supplied_eca_overlap_voxels", "evidence",
    ]
    with (folder / "contacts.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(contact_rows)
    with (folder / "inward_tracks.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "contact_id", "depth_from_boundary", "slice", "y", "x"])
        writer.writerows(track_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segmentation", type=Path, default=ROOT,
                        help="Project root containing raw scans and saved vessel segmentation outputs.")
    parser.add_argument("--output", type=Path, default=MAP_OUTPUT_DIR, help="Folder for maps/ and tables/.")
    args = parser.parse_args()
    annotations = json.loads(ANNOTATIONS.read_text(encoding="utf-8"))
    maps, tables = args.output / "maps", args.output / "tables"
    maps.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    contact_rows, track_rows, outlines = [], [], {}

    for case, annotation in annotations.items():
        raw_folder = args.segmentation / DATA_DIR.relative_to(ROOT)
        results = args.segmentation / OUTPUT_DIR.relative_to(ROOT) / "final_vessel_segmentation" / case
        volume = np.load(raw_folder / f"{case}_input.npy", mmap_mode="r", allow_pickle=False)
        with np.load(results / f"{case}_vessel_groups.npz", allow_pickle=False) as archive:
            labels = archive["group_labels"]
        if volume.ndim != 3 or volume.shape != labels.shape or volume.shape[0] <= TRACE_DEPTH:
            raise ValueError(f"Incompatible raw volume and group labels for {case}.")
        reference_path = raw_folder / f"{case}_eca_mask.npy"
        reference = np.load(reference_path, mmap_mode="r", allow_pickle=False) if reference_path.exists() else None
        if reference is not None and reference.shape != volume.shape:
            raise ValueError(f"ECA reference shape differs from the raw image for {case}.")
        with (results / f"{case}_boundary_contacts.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if any(row["side"] not in COLORS for row in rows):
            raise ValueError(f"Unrecognized boundary side in the contact CSV for {case}.")

        window = np.percentile(volume[::3, ::4, ::4], (38, 99.7))
        for side, z in (("first", 0), ("last", volume.shape[0] - 1)):
            reference_plane = reference[z] != 0 if reference is not None else None
            contacts = boundary_contacts(labels, [row for row in rows if row["side"] == side],
                                         annotation, side, z, reference_plane)
            outline = outer_tissue_mask(volume[z])
            outlines[f"case_{case}_{side}"] = outline
            path = maps / f"{case}_{side}.png"
            write_map(path, case, side, z, volume[z], outline, reference_plane, contacts,
                      annotation[side], window)
            for contact in contacts:
                _, y, x = contact.center
                contact_rows.append({
                    "case": case, "contact_id": contact.identifier, "side": side, "slice": z,
                    "y": y, "x": x, "group": contact.group,
                    "patch_voxels": int(contact.patch.sum()) if contact.patch is not None else None,
                    "track_depth_slices": len(contact.track) - 1 if contact.track else None,
                    "anatomy": contact.anatomy, "identity_confidence": contact.confidence,
                    "expected_antegrade_flow": contact.expected_flow,
                    "supplied_eca_overlap_voxels": contact.eca_overlap, "evidence": contact.evidence,
                })
                track_rows.extend((case, contact.identifier, depth, *point)
                                  for depth, point in enumerate(contact.track))
            print(f"{case} slice {z}: {sum(item.group is not None for item in contacts)} segmented contacts")

    write_tables(tables, contact_rows, track_rows)
    np.savez_compressed(tables / "outer_tissue_outlines.npz", **outlines)


if __name__ == "__main__":
    main()
