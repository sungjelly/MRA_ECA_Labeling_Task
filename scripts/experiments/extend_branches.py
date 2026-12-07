"""Extend selected baseline components through high local contrast for visual review."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage

from scripts.project_paths import DATA_DIR, OUTPUT_DIR, ROOT
from scripts.segmentation.hessian_vesselness import bright_tube_response, sampled_hessian, smoothed_hessian_input
from scripts.segmentation.normalization import CONNECTIVITY_RANKS, Landmarks, local_contrast
from scripts.viewers.make_segmentation_viewer import write_segmentation_viewer


HESSIAN_SCALES = ((0.60, 1.0, 1.0), (0.85, 1.4, 1.4))
DISTAL_DISTANCE = 4  # Chebyshev voxel distance from the original component


def grow_additions(labels, contrast, component_ids, threshold, steps, neighbors):
    """Return new voxel owners without changing or joining the original label IDs."""
    owners = np.zeros_like(labels)
    collisions = np.zeros(labels.shape, dtype=bool)
    available = (labels == 0) & (contrast >= threshold)
    for component_id in component_ids:
        core = labels == component_id
        foreign = (labels != 0) & ~core
        allowed = available & ~ndimage.binary_dilation(foreign, structure=neighbors)
        reached = ndimage.binary_dilation(core, structure=neighbors, mask=allowed, iterations=steps)
        # The mask freezes the original core, so only background voxels become claims.
        added = reached & allowed
        collisions |= (owners != 0) & added
        owners[added] = component_id

    # Resolve contested and touching additions without favoring the order of IDs.
    if len(component_ids) > 1:
        owners[collisions] = 0
        for component_id in component_ids:
            claim = owners == component_id
            foreign = (owners != 0) & ~claim
            collisions |= claim & ndimage.binary_dilation(foreign, structure=neighbors)
        if collisions.any():
            owners[collisions] = 0
            for component_id in component_ids:
                claim = owners == component_id
                retained = ndimage.binary_dilation(
                    labels == component_id, structure=neighbors, mask=claim, iterations=steps
                )
                owners[claim & ~retained] = 0
    return owners


def hessian_review(raw: np.ndarray, points: tuple, landmarks: Landmarks) -> tuple[np.ndarray, np.ndarray]:
    """Measure fine-scale bright-tube shape and curvature only at added voxels."""
    score = np.zeros(points[0].size, dtype=np.float32)
    curvature = np.zeros_like(score)
    if not score.size:
        return score, curvature

    # Reuse the earlier Frangi shape terms, with no curvature gate or direction tracking.
    intensity = (raw.astype(np.float32) - landmarks.tissue) / landmarks.bright_span
    for scale in HESSIAN_SCALES:
        padded = smoothed_hessian_input(intensity, scale, mode="reflect")
        response, magnitude = bright_tube_response(sampled_hessian(padded, points, scale))
        better = response > score
        score[better] = response[better]
        curvature[better] = magnitude[better]
    return score, curvature


def measure_additions(owners, intensity, intensity_cutoff, distances, component_ids) -> list[dict]:
    rows = []
    for component_id in component_ids:
        added = owners == component_id
        offsets = distances[component_id][added]
        rows.append({
            "component_id": component_id,
            "added_voxels": int(added.sum()),
            "below_baseline_growth_intensity": int(np.count_nonzero(intensity[added] < intensity_cutoff)),
            "distance_at_least_four_voxels": int(np.count_nonzero(offsets >= DISTAL_DISTANCE)),
            "max_distance_voxels": int(offsets.max(initial=0)),
        })
    return rows


def run(case_id: str, component_ids: list[int], steps: int, contrast_rule: str, output_dir: Path) -> None:
    baseline_dir = OUTPUT_DIR / "baseline" / case_id
    calibration_path = baseline_dir / f"{case_id}_calibration.json"
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    raw = np.load(DATA_DIR / f"{case_id}_input.npy", mmap_mode="r", allow_pickle=False)
    baseline = np.load(baseline_dir / f"{case_id}_vessel_labels.npy", mmap_mode="r", allow_pickle=False)
    if raw.shape != baseline.shape or raw.shape != tuple(calibration["shape_slice_y_x"]):
        raise ValueError("The scan and baseline labels must match the calibration shape.")

    boxes = ndimage.find_objects(baseline)
    if any(index < 1 or index > len(boxes) or boxes[index - 1] is None for index in component_ids):
        raise ValueError(f"Select existing component IDs from case {case_id}.")
    selected_boxes = [boxes[index - 1] for index in component_ids]
    depths = sorted({4, 10, 15, steps})
    margin = max(depths) + 7  # Includes the Hessian filter radius and finite difference stencil.
    crop = tuple(slice(max(0, min(box[axis].start for box in selected_boxes) - margin),
                       min(size, max(box[axis].stop for box in selected_boxes) + margin))
                 for axis, size in enumerate(raw.shape))
    lower = np.array([axis.start for axis in crop], dtype=np.int32)
    labels = baseline[crop]
    intensity = raw[crop]
    landmarks = Landmarks(**calibration["landmarks"])
    sigma = calibration["rules"]["in_plane_gaussian_sigma_voxels"]
    cutoffs = calibration["cutoffs"]
    neighbors = ndimage.generate_binary_structure(
        3, CONNECTIVITY_RANKS[calibration["rules"]["connectivity_neighbors"]]
    )
    contrast = np.empty(labels.shape, dtype=np.float32)
    for index, plane in enumerate(raw[crop[0]]):
        # Use the complete plane so that cropping cannot change the contrast measurement.
        contrast[index] = local_contrast(plane.astype(np.float64), landmarks, sigma)[crop[1:]]
    distances = {int(i): ndimage.distance_transform_cdt(labels != i, metric="chessboard") for i in component_ids}

    print(f"Testing contrast-only continuation for {case_id} components {component_ids}", flush=True)
    rows = []
    selected = grow_additions(labels, contrast, component_ids, cutoffs[f"{contrast_rule}_contrast"], steps,
                              neighbors)
    for rule in ("seed", "grow"):
        threshold = cutoffs[f"{rule}_contrast"]
        for depth in depths:
            if (rule, depth) == (contrast_rule, steps):
                owners = selected
            else:
                owners = grow_additions(labels, contrast, component_ids, threshold, depth, neighbors)
            measurements = measure_additions(owners, intensity, cutoffs["grow_intensity_raw"], distances, component_ids)
            rows.extend({"contrast_from_baseline": rule, "contrast_cutoff": threshold, "steps": depth,
                         **measurement} for measurement in measurements)

    points = np.nonzero(selected)
    ids = selected[points]
    added_intensity = intensity[points]
    point_distances = np.empty(ids.size, dtype=np.int32)
    for component_id in component_ids:
        matches = ids == component_id
        point_distances[matches] = distances[component_id][tuple(axis[matches] for axis in points)]
    shape_score, curvature = hessian_review(intensity, points, landmarks)
    summary = []
    for row in rows:
        if (row["contrast_from_baseline"], row["steps"]) != (contrast_rule, steps):
            continue
        component_id = row["component_id"]
        group = ids == component_id
        distal = group & (point_distances >= DISTAL_DISTANCE)
        near = group & ~distal
        summary.append({**row, "baseline_voxels": int(np.count_nonzero(labels == component_id)),
                        "median_added_raw_intensity": float(np.median(added_intensity[group])) if group.any() else None,
                        "median_near_hessian_score": float(np.median(shape_score[near])) if near.any() else None,
                        "median_distal_hessian_score": float(np.median(shape_score[distal])) if distal.any() else None})

    merged = baseline.copy()
    additions = np.zeros(baseline.shape, dtype=bool)
    additions[crop][points] = True
    merged[crop][points] = ids
    details = {
        "case_id": case_id,
        "baseline_calibration": calibration_path.relative_to(ROOT).as_posix(),
        "allowed_steps": steps,
        "contrast_cutoff": cutoffs[f"{contrast_rule}_contrast"],
        "connectivity_neighbors": calibration["rules"]["connectivity_neighbors"],
        "distal_distance_definition": "Chebyshev distance from original component in voxels",
        "hessian_review_scales_slice_y_x": HESSIAN_SCALES,
        "components": summary,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".building-", dir=output_dir) as scratch:
        staging = Path(scratch)
        np.save(staging / f"{case_id}_extended_labels.npy", merged, allow_pickle=False)
        np.savez_compressed(
            staging / f"{case_id}_added_voxels.npz", coordinates_slice_y_x=np.column_stack(points) + lower,
            component_id=ids, distance_voxels=point_distances, raw_intensity=added_intensity,
            local_contrast=contrast[points], hessian_shape=shape_score, hessian_curvature=curvature,
        )
        with (staging / f"{case_id}_sensitivity.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        write_segmentation_viewer(staging / f"{case_id}_branch_extension.html", case_id, raw, merged,
                                  extension_mask=additions)
        settings = staging / f"{case_id}_extension.json"
        settings.write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
        for path in staging.iterdir():
            if path != settings:
                path.replace(output_dir / path.name)
        settings.replace(output_dir / settings.name)
    print(f"{int(additions.sum()):,} added voxels in {output_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("12869", "709850"), default="709850")
    parser.add_argument("--components", nargs="+", type=int, default=[1, 5])
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--contrast", choices=("seed", "grow"), default="seed",
                        help="Use the baseline tissue contrast cutoff for seeding or growth.")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive.")
    run(args.case, list(dict.fromkeys(args.components)), args.steps, args.contrast,
        args.output_dir or OUTPUT_DIR / "branch_extension" / args.case)


if __name__ == "__main__":
    main()
