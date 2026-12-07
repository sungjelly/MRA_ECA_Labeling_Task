"""Rank vessel groups by radial distance relative to each scan's head-size estimate."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage

from scripts.diagnostics.score_eca_distance import load_case, slice_scores, summarize_groups, write_csv
from scripts.diagnostics.slice_boundary_maps.head_outline_review import render_head_outline_review
from scripts.diagnostics.slice_boundary_maps.tissue_outline import outer_tissue_mask
from scripts.project_paths import DATA_DIR, OUTPUT_DIR
from scripts.segment_vessels import FINAL_OUTPUT_DIR


# Closest visible skull-base levels in the two stacks, with inclusive slice bounds.
REFERENCE_SLICES = {"12869": (1, 5), "709850": (75, 79)}
CLOSING_RADIUS_PX = 6


def trace_tissue(volume):
    outlines = np.array([outer_tissue_mask(image, closing_radius=CLOSING_RADIUS_PX) for image in volume])
    centers = np.array([ndimage.center_of_mass(outline) for outline in outlines])
    areas = np.count_nonzero(outlines, axis=(1, 2))
    touches_frame = (
        outlines[:, 0, :].any(axis=1) | outlines[:, -1, :].any(axis=1)
        | outlines[:, :, 0].any(axis=1) | outlines[:, :, -1].any(axis=1)
    )
    return outlines, centers, areas, touches_frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--segmentation-dir", type=Path, default=FINAL_OUTPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "eca_distance_scores" / "head_normalized")
    args = parser.parse_args()

    scale_rows, geometry_rows, component_rows, slice_rows = [], [], [], []
    outline_masks = {}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".building-", dir=args.output_dir) as temporary:
        staging = Path(temporary)
        for case, (first, last) in REFERENCE_SLICES.items():
            volume, labels = load_case(case, args.input_dir, args.segmentation_dir)
            if not 0 <= first <= last < len(volume):
                raise ValueError(f"Calibration range {first}–{last} is outside the volume for {case}.")
            outlines, centers, areas, touches_frame = trace_tissue(volume)
            calibration = slice(first, last + 1)
            if touches_frame[calibration].any():
                raise ValueError(f"A calibration outline reaches the image edge for {case}.")
            radii = np.sqrt(areas / np.pi)
            median_area = float(np.median(areas[calibration]))
            scale = float(np.sqrt(median_area / np.pi))
            scale_rows.append((case, first, last, last - first + 1, median_area, scale,
                               float(radii[calibration].min()), float(radii[calibration].max())))
            outline_masks[f"case_{case}"] = outlines
            geometry_rows.extend(
                (case, z, *center, int(areas[z]), float(radii[z]), bool(touches_frame[z]), first <= z <= last)
                for z, center in enumerate(centers)
            )

            groups, _, distances, patch_counts = slice_scores(volume, labels, centers=centers)
            summaries = summarize_groups(groups, distances, patch_counts)
            for rank, (group, scored, total, split, sum_px, mean_px) in enumerate(summaries, 1):
                component_rows.append((case, rank, group, scored, total, split, scale,
                                       sum_px, mean_px, sum_px / scale, mean_px / scale))
            for z, center in enumerate(centers):
                for col, group in enumerate(groups):
                    count = int(patch_counts[z, col])
                    distance = float(distances[z, col]) if count else None
                    normalized = distance / scale if distance is not None else None
                    slice_rows.append((case, int(group), z, *center, count, distance, normalized))

            render_head_outline_review(staging / f"{case}_outline_review.png", case, volume, outlines, centers,
                                       tuple(range(first, last + 1)), scale)
            print(f"{case}: {len(outlines)} outlines, {len(groups)} groups, effective head radius {scale:.3f} px")

        write_csv(staging / "head_scales.csv", (
            "case", "reference_first_slice", "reference_last_slice", "reference_slice_count", "median_area_px2",
            "head_radius_px", "reference_min_radius_px", "reference_max_radius_px",
        ), scale_rows)
        write_csv(staging / "head_slice_geometry.csv", (
            "case", "slice", "center_y", "center_x", "outline_area_px2", "outline_radius_px",
            "outline_touches_frame", "used_for_head_scale",
        ), geometry_rows)
        write_csv(staging / "component_scores.csv", (
            "case", "rank", "group", "scored_slices", "total_slices", "multi_patch_slices", "head_radius_px",
            "sum_distance_px", "mean_distance_px", "sum_head_radii", "mean_head_radii",
        ), component_rows)
        write_csv(staging / "slice_scores.csv", (
            "case", "group", "slice", "center_y", "center_x", "patches", "mean_patch_distance_px",
            "mean_patch_distance_head_radii",
        ), slice_rows)
        np.savez_compressed(staging / "head_outlines.npz", **outline_masks)
        for path in staging.iterdir():
            path.replace(args.output_dir / path.name)


if __name__ == "__main__":
    main()
