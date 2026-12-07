"""Build the target ECA mask and labeled 3D image for the labeling assignment."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage

from scripts.diagnostics.score_eca_distance import NEIGHBORS, load_case
from scripts.project_paths import DATA_DIR, OUTPUT_DIR, ROOT
from scripts.segment_vessels import FINAL_OUTPUT_DIR


CUTOFF = 0.40
GROWTH_PERCENTAGES = np.arange(51)
GROWTH_FRACTIONS = GROWTH_PERCENTAGES / 100
DEFAULT_SCORES = OUTPUT_DIR / "eca_distance_scores" / "head_normalized" / "component_scores.csv"


def load_scores(path, case, labels):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["case"] == case]
    scores = {int(row["group"]): float(row["mean_head_radii"]) for row in rows}
    groups = set(np.unique(labels)) - {0}
    if len(rows) != len(scores) or scores.keys() != groups or not np.isfinite(list(scores.values())).all():
        raise ValueError(f"Scores must cover each final vessel group in case {case} exactly once.")
    selected = {group: score for group, score in scores.items() if score >= CUTOFF}
    if not selected:
        raise ValueError(f"No groups meet the ECA distance cutoff in case {case}.")
    return selected


def slice_growth(plane, groups, maximum_growth):
    """Find each voxel's first eligible relative growth and source group."""
    onset = np.full(plane.shape, np.inf)
    owner = np.zeros_like(plane)
    group_boxes = ndimage.find_objects(plane)
    for group in sorted(groups):
        if group > len(group_boxes) or group_boxes[group - 1] is None:
            continue
        group_box = group_boxes[group - 1]
        group_offset = np.array([axis.start for axis in group_box])
        patches, _ = ndimage.label(plane[group_box] == group, structure=NEIGHBORS)
        for patch, box in enumerate(ndimage.find_objects(patches), 1):
            patch_mask = patches[box] == patch
            radius = np.sqrt(np.count_nonzero(patch_mask) / np.pi)
            padding = int(np.ceil(maximum_growth * radius + 0.5))
            start = group_offset + [axis.start for axis in box]
            stop = start + patch_mask.shape
            lo = np.maximum(start - padding, 0)
            hi = np.minimum(stop + padding, plane.shape)
            region = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi, strict=True))
            core = tuple(slice(int(a), int(b)) for a, b in zip(start - lo, stop - lo, strict=True))
            local_patch = np.zeros(tuple(hi - lo), dtype=bool)
            local_patch[core] = patch_mask
            distance = ndimage.distance_transform_edt(~local_patch)
            required = np.maximum(distance - 0.5, 0) / radius

            local_labels = plane[region]
            local_onset = onset[region]
            local_owner = owner[region]
            # Preserve all existing vessel voxels assigned to a different group.
            eligible = ((local_labels == 0) | (local_labels == group)) & (required < local_onset)
            local_onset[eligible] = required[eligible]
            local_owner[eligible] = group
    return onset, owner


def calibration_sweep(labels, reference, groups):
    """Count predictions and true positives at each tested growth percentage."""
    predicted = np.zeros(len(GROWTH_FRACTIONS), dtype=np.int64)
    hits = np.zeros_like(predicted)
    maximum = GROWTH_FRACTIONS[-1]
    for plane, truth in zip(labels, reference, strict=True):
        onset, _ = slice_growth(plane, groups, maximum)
        reachable = onset <= maximum
        first_step = np.searchsorted(GROWTH_FRACTIONS, onset[reachable])
        predicted += np.bincount(first_step, minlength=len(predicted))
        hits += np.bincount(first_step[truth[reachable]], minlength=len(hits))
    predicted = predicted.cumsum()
    hits = hits.cumsum()
    dice = 2 * hits / (predicted + np.count_nonzero(reference))
    return predicted, hits, dice


def grow_target(labels, groups, fraction):
    expanded = np.zeros_like(labels)
    for z, plane in enumerate(labels):
        onset, owner = slice_growth(plane, groups, fraction)
        expanded[z] = np.where(onset <= fraction, owner, 0)
    seeds = np.isin(labels, list(groups))
    mask = expanded != 0
    if np.any(seeds & ~mask) or np.any(mask & (labels != 0) & (expanded != labels)):
        raise ValueError("Vessel expansion failed to preserve the labeled seed or an adjacent group.")
    return expanded, int(np.count_nonzero(seeds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--segmentation-dir", type=Path, default=FINAL_OUTPUT_DIR)
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "eca_submission")
    args = parser.parse_args()

    _, reference_labels = load_case("12869", args.input_dir, args.segmentation_dir)
    reference_mask = np.load(args.input_dir / "12869_eca_mask.npy", mmap_mode="r", allow_pickle=False)
    if reference_mask.shape != reference_labels.shape or reference_mask.dtype != np.uint8 or np.any(reference_mask > 1):
        raise ValueError("The supplied ECA mask must be binary uint8 and aligned with the reference labels.")
    reference = reference_mask != 0
    reference_selected = load_scores(args.scores, "12869", reference_labels)
    matched = set(reference_selected) & set(map(int, np.unique(reference_labels[reference])))
    if not matched:
        raise ValueError("No selected reference group overlaps the supplied ECA example.")
    predicted, hits, dice = calibration_sweep(reference_labels, reference, matched)
    selected_predicted, selected_hits, selected_dice = calibration_sweep(reference_labels, reference, reference_selected)
    best = int(np.argmax(dice))
    growth_pct = int(GROWTH_PERCENTAGES[best])
    fraction = GROWTH_FRACTIONS[best]
    print(f"Reference groups reaching {CUTOFF:.2f}: {sorted(reference_selected)}. Matched groups: {sorted(matched)}.")
    for step in sorted({0, 20, best}):
        print(
            f"+{GROWTH_PERCENTAGES[step]}%: matched {hits[step]:,} hits / {predicted[step]:,} predicted, "
            f"Dice {dice[step]:.4f}; all selected {selected_hits[step]:,} hits / "
            f"{selected_predicted[step]:,} predicted, Dice {selected_dice[step]:.4f}."
        )

    _, target_labels = load_case("709850", args.input_dir, args.segmentation_dir)
    target_selected = load_scores(args.scores, "709850", target_labels)
    expanded, seed_voxels = grow_target(target_labels, target_selected, fraction)
    mask = (expanded != 0).astype(np.uint8)
    print(f"709850: +{growth_pct}% nominal diameter, groups {sorted(target_selected)}, "
          f"{seed_voxels:,} -> {np.count_nonzero(mask):,} positive voxels.")

    from scripts.viewers.render_eca_submission import render_eca_submission

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".building-", dir=args.output_dir) as temporary:
        staging = Path(temporary)
        np.save(staging / "709850_eca_mask.npy", mask, allow_pickle=False)
        render_eca_submission(staging / "709850_eca_3d.png", target_labels, expanded, target_selected, growth_pct)
        for path in staging.iterdir():
            path.replace(args.output_dir / path.name)


if __name__ == "__main__":
    main()
