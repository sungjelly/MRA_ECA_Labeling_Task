"""Register all available TopBrain labels and export whole-component ECA masks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from shutil import rmtree
from uuid import uuid4

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

from scripts.labeling.component_widening import WIDENING_FRACTION, widen_components
from scripts.labeling.register_topbrain_direct import (
    POSE_TOLERANCE, NativeGeometry, ReferenceGeometry, fit_reference, native_distance_grid,
)
from scripts.labeling.topbrain_common import (
    ATLAS_DIR, CASES, ECA_CODES, FIT_DIR, MAX_ECA_DISTANCE_MM, MAX_TEMPLATES, MIN_COMPONENT_SIZE,
    MIN_COMPONENT_SUPPORT, MIN_ECA_LEAD_MM, MIN_ECA_VOTES, MIN_SLICE_SUPPORT, MIN_SLICE_VOXELS,
    MIN_SUPPORTED_SLICES, MIN_TEMPLATES, TRUNK_CODES, agreement, group_components, json_value,
    load_atlas_paths, read_template_labels,
)
from scripts.project_paths import DATA_DIR, OUTPUT_DIR


MIN_FORWARD = 0.25
MIN_REVERSE = 0.45
MIN_MATCHED_CODES = 3
SCORE_WINDOW = 0.09


def fit_passes(fit):
    return (fit["held_out_forward"] >= MIN_FORWARD and fit["training_reverse"] >= MIN_REVERSE
            and len(fit["matched_reference_codes"]) >= MIN_MATCHED_CODES)


def pose_votes(image, reference, points, matrix, trees):
    """Vote for ECA or a competing annotation by physical distance."""
    world = nib.affines.apply_affine(matrix, points)
    atlas_grid = nib.affines.apply_affine(np.linalg.inv(image.affine), world)
    covered = np.all((atlas_grid >= -0.5) & (atlas_grid < np.asarray(image.shape) - 0.5), axis=1)
    # The NIfTI's empty margins do not provide annotation coverage.
    bottom, top = reference.points[:, 2].min(), reference.points[:, 2].max()
    covered &= (world[:, 2] >= bottom) & (world[:, 2] <= top)
    eca_tree, other_tree, eca_codes = trees
    radius = MAX_ECA_DISTANCE_MM + MIN_ECA_LEAD_MM
    eca_dist, nearest_eca = eca_tree.query(world, distance_upper_bound=radius)
    other_dist, _ = other_tree.query(world, distance_upper_bound=radius)
    positive = covered & (eca_dist <= MAX_ECA_DISTANCE_MM) & (eca_dist + MIN_ECA_LEAD_MM <= other_dist)
    trunk = np.zeros(len(points), dtype=bool)
    trunk[positive] = np.isin(eca_codes[nearest_eca[positive]], TRUNK_CODES)
    negative = covered & (other_dist <= MAX_ECA_DISTANCE_MM) & (other_dist + MIN_ECA_LEAD_MM <= eca_dist)
    return np.column_stack((covered, positive, trunk, negative))


def fit_template(path, cases):
    image, labels = read_template_labels(path)
    reference = ReferenceGeometry.from_labels(image, labels)
    del labels
    eca = np.isin(reference.codes, ECA_CODES)
    trees = cKDTree(reference.points[eca]), cKDTree(reference.points[~eca]), reference.codes[eca]
    results = {}
    for case, native, points, grid in cases:
        fits = fit_reference(native, reference, native_grid=grid)
        passing = [fit for fit in fits if fit_passes(fit)]
        if not passing:
            continue
        preferred = passing[0]
        opposite = [fit for fit in fits if fit["handedness"] != preferred["handedness"]]
        alternative = next((fit for fit in opposite if fit_passes(fit)), opposite[0])
        poses = [preferred]
        if preferred["score"] - alternative["score"] <= POSE_TOLERANCE and fit_passes(alternative):
            poses.append(alternative)
        votes = np.mean([pose_votes(image, reference, points, pose["native_zyx_to_ras_xyz"], trees)
                         for pose in poses], axis=0, dtype=np.float32)
        atlas_points = nib.affines.apply_affine(np.linalg.inv(preferred["native_zyx_to_ras_xyz"]),
                                               reference.sampled_points)
        inside = np.all((atlas_points >= -0.5) & (atlas_points < np.asarray(native.shape) - 0.5), axis=1)
        row = {"template": path.name, "preferred": preferred, "other_handedness": alternative,
               "handednesses_voting": [pose["handedness"] for pose in poses], "used": True}
        results[case] = row, votes, (atlas_points[inside], reference.sampled_codes[inside])
    return results


def initialize_worker(jobs):
    global worker_jobs
    worker_jobs = [(*job, native_distance_grid(job[1])) for job in jobs]


def fit_worker(path):
    return fit_template(path, worker_jobs)


def classify_components(points, groups, eca_votes, other_votes):
    """Classify entire 26-connected components within each native group."""
    eca = (eca_votes >= MIN_ECA_VOTES) & (eca_votes > other_votes)
    other = (other_votes >= MIN_ECA_VOTES) & (other_votes > eca_votes)
    included = np.zeros(len(points), dtype=bool)
    component_at_point = np.zeros(len(points), dtype=np.int32)
    decisions = []
    for group in np.unique(groups):
        members = np.flatnonzero(groups == group)
        labels, count = group_components(points[members])
        component_at_point[members] = labels
        for component in range(1, count + 1):
            part = members[labels == component]
            z = points[part, 0]
            size_by_slice = np.bincount(z)
            evidence_by_slice = np.bincount(z, weights=eca[part])
            strong = (evidence_by_slice >= MIN_SLICE_VOXELS) & (evidence_by_slice >= MIN_SLICE_SUPPORT * size_by_slice)
            strong_slices = int(strong.sum())
            positive = int(eca[part].sum())
            competing = int(other[part].sum())
            supported = (len(part) >= MIN_COMPONENT_SIZE and positive >= MIN_COMPONENT_SUPPORT * len(part)
                         and strong_slices >= MIN_SUPPORTED_SLICES)
            selected = supported and positive > competing
            mixed = strong_slices >= MIN_SUPPORTED_SLICES and competing >= positive
            included[part] = selected
            decisions.append({
                "group": int(group), "component": component, "voxels": len(part),
                "slice_min": int(z.min()), "slice_max": int(z.max()),
                "eca_supported_voxels": positive, "competing_supported_voxels": competing,
                "eca_supported_fraction": positive / len(part), "eca_supported_slices": strong_slices,
                "max_eca_votes": float(eca_votes[part].max()),
                "decision": "ECA candidate" if selected else "Mixed support" if mixed else "Unresolved",
                "selected": selected,
            })
    return included, component_at_point, decisions


def export_components(case, groups, points, output, qc, votes, preview, input_dir):
    from scripts.viewers.render_direct_topbrain_eca import render_direct_topbrain_eca

    covered, eca_votes, trunk_votes, other_votes = votes
    indices = tuple(points.T)
    point_groups = groups[indices]
    included, component, decisions = classify_components(points, point_groups, eca_votes, other_votes)
    _, representatives, component_ids = np.unique(
        np.column_stack((point_groups, component)), axis=0, return_index=True, return_inverse=True,
    )
    component_labels = np.zeros(groups.shape, dtype=np.min_scalar_type(len(representatives)))
    component_labels[indices] = component_ids + 1
    eca_label = np.zeros(len(representatives) + 1, dtype=np.uint8)
    eca_label[1:] = included[representatives]
    candidate = eca_label[widen_components(component_labels)]
    del component_labels

    original_voxels = int(np.count_nonzero(included))
    candidate_voxels = int(np.count_nonzero(candidate))
    selected_slices = points[included, 0]
    qc.update(label_unit="26-connected component within a native group", components=decisions,
              vessel_voxels=len(points), candidate_voxels=candidate_voxels,
              candidate_components=sum(row["selected"] for row in decisions),
              candidate_slice_range=[int(selected_slices.min()), int(selected_slices.max())] if selected_slices.size else None,
              candidate_with_trunk_vote=int(np.count_nonzero(included & (trunk_votes > 0))),
              widening={"nominal_diameter_fraction": WIDENING_FRACTION,
                        "selected_component_voxels": original_voxels,
                        "added_eca_voxels": candidate_voxels - original_voxels})
    reference = None
    reference_path = input_dir / f"{case}_eca_mask.npy"
    if reference_path.is_file():
        reference = np.load(reference_path, allow_pickle=False, mmap_mode="r")
        if reference.shape != groups.shape:
            raise ValueError(f"{reference_path} does not match the native shape.")
        reference_points = reference[indices] > 0
        qc["supplied_example"] = {**agreement(candidate > 0, reference > 0),
                                  "marked_on_vessel_support": int(reference_points.sum())}
        for row in decisions:
            member = (point_groups == row["group"]) & (component == row["component"])
            row["supplied_example_overlap"] = int(np.count_nonzero(member & reference_points))

    mixed = np.zeros(len(points), dtype=bool)
    for row in decisions:
        if row["decision"] == "Mixed support":
            mixed |= (point_groups == row["group"]) & (component == row["component"])
    mixed_mask = np.zeros(groups.shape, dtype=bool)
    mixed_mask[indices] = mixed
    pixel, spacing = [np.median([row["preferred"][key] for row in qc["fits"] if row["used"]])
                      for key in ("pixel_mm", "slice_mm")]
    volume = np.load(input_dir / f"{case}_input.npy", mmap_mode="r", allow_pickle=False)
    output.mkdir(parents=True, exist_ok=True)
    staging = output / f".building-{uuid4().hex}"
    staging.mkdir()
    try:
        np.save(staging / f"{case}_eca_mask.npy", candidate, allow_pickle=False)
        np.savez_compressed(staging / "voxel_evidence.npz", native_zyx=points, group=point_groups,
                            component=component, covered=covered, eca_votes=eca_votes, trunk_votes=trunk_votes,
                            other_votes=other_votes, selected=included)
        with (staging / "component_decisions.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(decisions[0]))
            writer.writeheader()
            writer.writerows(decisions)
        (staging / "registration_qc.json").write_text(
            json.dumps(qc, indent=2, default=json_value) + "\n", encoding="utf-8")
        render_direct_topbrain_eca(staging, case, volume, groups, candidate,
                                   voxel_spacing_zyx=(spacing, pixel, pixel), reference_mask=reference,
                                   atlas_points_zyx=preview[0], atlas_point_codes=preview[1], mixed_mask=mixed_mask)
        for path in staging.iterdir():
            path.replace(output / path.name)
    finally:
        rmtree(staging)
    print(f"{case}: {qc['candidate_components']} ECA components, {candidate_voxels:,} voxels after widening "
          f"({candidate_voxels - original_voxels:,} added) from "
          f"{qc['selected_template_count']}/{qc['template_count']} references.", flush=True)


def save_case(case, results, groups, points, output, template_count, input_dir):
    passing = sorted(results, key=lambda result: result[0]["preferred"]["score"], reverse=True)
    if len(passing) < MIN_TEMPLATES:
        raise ValueError(f"{case}: only {len(passing)} references passed the direct geometry screen.")
    cutoff = passing[0][0]["preferred"]["score"] - SCORE_WINDOW
    close = sum(row["preferred"]["score"] >= cutoff for row, _, _ in passing)
    selected = passing[:min(MAX_TEMPLATES, max(MIN_TEMPLATES, close))]
    qc = {"case": case, "native_shape_zyx": groups.shape, "source": "TopBrain v1 MRA annotations",
          "fit_includes_eca_codes": True, "objective": "-forward**0.4 * reverse**0.6 + regularization",
          "template_count": template_count, "selected_template_count": len(selected),
          "preview_template": selected[0][0]["template"], "fits": [row for row, _, _ in selected]}
    votes = np.sum([votes for _, votes, _ in selected], axis=0).T
    export_components(case, groups, points, output, qc, votes, selected[0][2], input_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--input-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--segmentation-dir", type=Path, default=OUTPUT_DIR / "final_vessel_segmentation")
    parser.add_argument("--atlas-dir", type=Path, default=ATLAS_DIR)
    parser.add_argument("--output-dir", type=Path, default=FIT_DIR)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")

    paths = load_atlas_paths(args.atlas_dir)
    groups_by_case, jobs, results = {}, [], {}
    for case in dict.fromkeys(args.case):
        with np.load(args.segmentation_dir / case / f"{case}_vessel_groups.npz", allow_pickle=False) as archive:
            groups = archive["group_labels"]
        mask = groups > 0
        groups_by_case[case] = groups
        jobs.append((case, NativeGeometry.from_mask(mask), np.column_stack(np.nonzero(mask)).astype(np.int32)))
        results[case] = []

    print(f"Fitting {len(paths)} TopBrain references for {', '.join(results)}.", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker, initargs=(jobs,)) as pool:
        for index, (path, batch) in enumerate(zip(paths, pool.map(fit_worker, paths), strict=True), 1):
            for case, result in batch.items():
                results[case].append(result)
            print(f"[{index}/{len(paths)}] {path.name}", flush=True)
    for case, _, points in jobs:
        save_case(case, results[case], groups_by_case[case], points, args.output_dir / case, len(paths), args.input_dir)


if __name__ == "__main__":
    main()
