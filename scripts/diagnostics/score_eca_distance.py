"""Rank segmented vessels by their mean distance from each slice's tissue center."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage

from scripts.diagnostics.slice_boundary_maps.tissue_outline import outer_tissue_mask
from scripts.project_paths import DATA_DIR, OUTPUT_DIR
from scripts.segment_vessels import FINAL_OUTPUT_DIR


CASES = ("12869", "709850")
NEIGHBORS = np.ones((3, 3), dtype=bool)


def slice_scores(volume, labels, *, centers=None):
    """Return one radius per group and occupied slice, weighting patches equally."""
    n_slices = len(volume)
    groups = np.unique(labels)
    groups = groups[groups != 0]
    group_columns = {int(group): column for column, group in enumerate(groups)}
    distances = np.full((n_slices, len(groups)), np.nan)
    patch_counts = np.zeros(distances.shape, dtype=np.intp)
    if centers is None:
        centers = np.array([ndimage.center_of_mass(outer_tissue_mask(image)) for image in volume])

    for z, (center, plane) in enumerate(zip(centers, labels, strict=True)):
        for group, bounds in enumerate(ndimage.find_objects(plane), start=1):
            if bounds is None:
                continue
            mask = plane[bounds] == group
            patches, count = ndimage.label(mask, structure=NEIGHBORS)
            centroids = np.array(ndimage.center_of_mass(mask, patches, np.arange(1, count + 1)))
            offset = np.array([axis.start for axis in bounds])
            radii = np.linalg.norm(centroids + offset - center, axis=1)
            column = group_columns[group]
            distances[z, column] = radii.mean()
            patch_counts[z, column] = count
    return groups, centers, distances, patch_counts


def load_case(case, input_dir, segmentation_dir):
    volume = np.load(input_dir / f"{case}_input.npy", mmap_mode="r", allow_pickle=False)
    with np.load(segmentation_dir / case / f"{case}_vessel_groups.npz", allow_pickle=False) as archive:
        labels = archive["group_labels"]
    if volume.ndim != 3 or volume.shape != labels.shape or labels.dtype.kind not in "ui" or np.any(labels < 0):
        raise ValueError(f"Expected matching 3D scan and nonnegative integer group labels for {case}.")
    return volume, labels


def case_rows(case, input_dir, segmentation_dir):
    volume, labels = load_case(case, input_dir, segmentation_dir)
    groups, centers, distances, patch_counts = slice_scores(volume, labels)
    details = [
        (case, int(group), z, *center, int(patch_counts[z, column]),
         float(distances[z, column]) if patch_counts[z, column] else None)
        for z, center in enumerate(centers)
        for column, group in enumerate(groups)
    ]
    summaries = summarize_groups(groups, distances, patch_counts)
    return [(case, rank, *row) for rank, row in enumerate(summaries, 1)], details


def summarize_groups(groups, distances, patch_counts):
    summaries = []
    for column, group in enumerate(groups):
        patch_count = patch_counts[:, column]
        observed = distances[patch_count > 0, column]
        summaries.append((
            int(group), len(observed), len(distances), int(np.count_nonzero(patch_count > 1)),
            float(observed.sum()), float(observed.mean()),
        ))
    summaries.sort(key=lambda row: (-row[-1], row[0]))
    return summaries


def write_csv(path, headers, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--segmentation-dir", type=Path, default=FINAL_OUTPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "eca_distance_scores")
    args = parser.parse_args()

    component_rows, slice_rows = [], []
    for case in CASES:
        components, slices = case_rows(case, args.input_dir, args.segmentation_dir)
        component_rows.extend(components)
        slice_rows.extend(slices)
        print(f"{case}: ranked {len(components)} components across {len(slices)} component-slice rows")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".building-", dir=args.output_dir) as temporary:
        staging = Path(temporary)
        write_csv(staging / "component_distance_scores.csv", (
            "case", "rank", "group", "scored_slices", "total_slices", "multi_patch_slices",
            "sum_distance_px", "mean_distance_px",
        ), component_rows)
        write_csv(staging / "slice_distance_scores.csv", (
            "case", "group", "slice", "center_y", "center_x", "patches", "mean_patch_distance_px",
        ), slice_rows)
        for path in staging.iterdir():
            path.replace(args.output_dir / path.name)


if __name__ == "__main__":
    main()
