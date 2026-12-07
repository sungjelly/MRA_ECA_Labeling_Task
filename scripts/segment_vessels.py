"""Segment slice-anchored vessels and extend their interior branches."""

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.project_paths import DATA_DIR, OUTPUT_DIR
from scripts.segmentation.boundary_vessels import (
    FINE_GAP_SETTINGS, SETTINGS as BOUNDARY_SETTINGS, anchor_vessels, boundary_contacts,
)
from scripts.segmentation.branch_joins import (
    BRANCH_AXIS_ANGLE, BRANCH_DISTANCE, BRANCH_MINIMUM_SCORE, BRANCH_TIP_ANGLE,
    BRIDGE_MAXIMUM_STRETCH, BRIDGE_TUBE_RADIUS, join_relaxed_branches,
)
from scripts.segmentation.directional_growth import segment_directional_support
from scripts.segmentation.endpoint_growth import extend_interior_branches
from scripts.segmentation.fine_gap_evidence import FineGapEvidence
from scripts.segmentation.hessian_vesselness import RAW_CURVATURE_SCALE, SCALES, candidate_vesselness
from scripts.segmentation.normalization import (
    BACKGROUND_SIGMA, SAMPLE_SEED, SAMPLE_SIZE, calibration_indices, estimate_cutoffs,
    estimate_landmarks, measure_volumes, reference_coverage,
)
from scripts.segmentation.vessel_width_profiles import measure_width_profiles
from scripts.segmentation.width_scoring import group_metrics, lookup_axes
from scripts.viewers.make_segmentation_viewer import write_segmentation_viewer


SEED_SCORE = 0.60
GROWTH_SCORE = 0.30
GROWTH_CONTRAST_PERCENTILE = 85
RELAXED_GROWTH_SCORE = 0.10
RELAXED_GROWTH_CONTRAST_PERCENTILE = 75
RELAXED_SEED_CONTRAST_PERCENTILE = 95
RELAXED_INTENSITY_OFFSET_SIGMA = 0.5
WALL_FILL_ROUNDS = 2
GROUP_SCORE_CUTOFF = 0.50
ENDPOINT_HESSIAN_THRESHOLD = 0.15
FINAL_OUTPUT_DIR = OUTPUT_DIR / "final_vessel_segmentation"
BOUNDARY_OUTPUT_DIR = OUTPUT_DIR / "boundary_connected_vessel_segmentation"
CONTROL_OUTPUT_DIR = OUTPUT_DIR / "boundary_connected_vessel_segmentation_control"
RELAXED_GROWTH_OUTPUT_DIR = OUTPUT_DIR / "boundary_connected_vessel_segmentation_relaxed_growth"
DEFAULT_FINE_GAP_REPAIR = True


@dataclass(frozen=True)
class VesselSegmentation:
    group_labels: np.ndarray
    subcomponents: np.ndarray
    bridge_mask: np.ndarray
    report: dict
    review: dict
    endpoint_growth_mask: np.ndarray | None = None


def realize_endpoint_joins(group_labels, subcomponents, accepted_joins):
    """Fill the sampled voxel chord of each gap already accepted by the strict join."""
    joins = []
    for join in accepted_joins:
        if join["kind"] != "endpoint":
            joins.append(join)
            continue

        a, b = join["a"], join["b"]
        steps = int(np.ceil(join["distance_voxels"] * 4))
        chord = np.rint(np.linspace(a, b, steps + 1)).astype(np.intp)
        _, encountered = np.unique(chord, axis=0, return_index=True)
        chord = chord[np.sort(encountered)]
        group = group_labels[tuple(a)]
        occupied = group_labels[tuple(chord.T)]
        if np.any((occupied != 0) & (occupied != group)):
            continue
        bridge = chord[occupied == 0]
        group_labels[tuple(bridge.T)] = group
        subcomponents[tuple(bridge.T)] = subcomponents[tuple(a)]
        joins.append({**join, "bridge_voxels": bridge.tolist()})
    return joins


def measure_groups(group_labels, subcomponents, scores, axes_at):
    """Score whole groups after local branch bridges have been added."""
    groups = []
    for group, box in enumerate(ndimage.find_objects(group_labels), start=1):
        if box is None:
            continue
        foreground = group_labels[box] == group
        origin = np.array([axis.start - 1 for axis in box], dtype=np.intp)
        profiles, lengths = measure_width_profiles(
            np.pad(foreground, 1), origin, axes_at, subcomponents,
        )
        values = scores[box][foreground]
        groups.append({"id": group, "voxels": len(values),
                       **group_metrics(profiles, lengths, values, GROUP_SCORE_CUTOFF)})
    return groups


def describe_output(group_labels, subcomponents, initial_groups, contacts, endpoint_mask=None):
    """Record each displayed subcomponent and its final group assignment."""
    foreground = group_labels != 0
    section_values = subcomponents[foreground]
    section_ids, example, sizes = np.unique(
        section_values, return_index=True, return_counts=True,
    )
    final_values = group_labels[foreground]
    if section_ids.size and section_ids[0] == 0:
        raise ValueError("Some final vessel voxels have no subcomponent.")
    assignment = np.zeros(int(section_ids.max(initial=0)) + 1, dtype=group_labels.dtype)
    assignment[section_ids] = final_values[example]
    if np.any(assignment[section_values] != final_values):
        raise ValueError("A final subcomponent belongs to more than one vessel group.")
    regions = [
        {"id": int(section), "group": int(assignment[section]), "voxels": int(size)}
        for section, size in zip(section_ids, sizes, strict=True)
    ]

    groups = []
    mapped = {}
    initial_values = initial_groups[foreground]
    if endpoint_mask is not None:
        initial_values[endpoint_mask[foreground]] = 0
    for group in np.unique(final_values).tolist():
        member = final_values == group
        source_ids = [int(i) for i in np.unique(initial_values[member]) if i]
        for source in source_ids:
            mapped.setdefault(source, []).append(group)
        groups.append({
            "id": group,
            "voxels": int(member.sum()),
            "source_groups": source_ids,
            "first_slice_contacts": sum(row["group"] == group and row["side"] == "first" for row in contacts),
            "last_slice_contacts": sum(row["group"] == group and row["side"] == "last" for row in contacts),
        })
    return regions, groups, mapped


def segment_volume(
    raw: np.ndarray, raw_curvature_scale: float, *,
    fine_gap_repair: bool = DEFAULT_FINE_GAP_REPAIR, relaxed_growth: bool = False,
    endpoint_growth: bool = True,
) -> VesselSegmentation:
    """Calibrate a raw scan and return its slice-anchored groups with branch continuations."""
    if (raw.ndim != 3 or not raw.size or raw.dtype.kind not in "fui"
            or not all(np.isfinite(plane).all() for plane in raw)):
        raise ValueError("Expected a nonempty, finite 3D NumPy scan in (slice, y, x) order.")
    if not np.isfinite(raw_curvature_scale) or raw_curvature_scale <= 0:
        raise ValueError("The raw Hessian curvature scale must be finite and positive.")

    # Rebuild the calibration from the raw volume, using the original tissue band.
    indices = calibration_indices(raw.size, SAMPLE_SIZE, SAMPLE_SEED)
    sample = raw.flat[indices].astype(np.float64)
    landmarks = estimate_landmarks(sample)
    normalized, contrast = measure_volumes(raw, landmarks)
    tissue = (sample != 0) & (np.abs(sample - landmarks.tissue) <= landmarks.tissue_sigma)
    tissue_contrast = contrast.flat[indices[tissue]]
    cutoffs = estimate_cutoffs(landmarks, tissue_contrast)
    seed_score, growth_score = SEED_SCORE, GROWTH_SCORE
    seed_raw, seed_normalized = cutoffs.seed_intensity_raw, cutoffs.seed_intensity_normalized
    seed_contrast = cutoffs.seed_contrast
    growth_raw = landmarks.tissue
    growth_percentile = GROWTH_CONTRAST_PERCENTILE
    if relaxed_growth:
        seed_score, growth_score = None, RELAXED_GROWTH_SCORE
        intensity_offset = RELAXED_INTENSITY_OFFSET_SIGMA * landmarks.tissue_sigma
        seed_raw -= intensity_offset
        seed_normalized = float(landmarks.normalize(seed_raw))
        growth_raw -= intensity_offset
        seed_contrast = float(np.percentile(tissue_contrast, RELAXED_SEED_CONTRAST_PERCENTILE))
        growth_percentile = RELAXED_GROWTH_CONTRAST_PERCENTILE
    growth_contrast = float(np.percentile(tissue_contrast, growth_percentile))
    seed_candidates = (normalized >= seed_normalized) & (contrast >= seed_contrast)
    eligible = (raw >= growth_raw) & (contrast >= growth_contrast)
    del normalized, contrast

    scores = candidate_vesselness(raw, eligible, landmarks, raw_curvature_scale, scales=SCALES)
    support = eligible & (scores >= growth_score)
    seeds = seed_candidates & (support if seed_score is None else scores >= seed_score)
    if np.any(seeds & ~support):
        raise ValueError("Some high-confidence seed voxels fall outside the growth support.")
    if relaxed_growth:
        eligible_count = int(np.count_nonzero(eligible))
        print(f"  Relaxed gates admitted {eligible_count:,} candidates, {support.sum():,} growth voxels, "
              f"and {seeds.sum():,} seeds", flush=True)

    directions = segment_directional_support(
        raw, scores, support, seeds, landmarks, scales=SCALES,
        raw_curvature_scale=raw_curvature_scale, wall_steps=WALL_FILL_ROUNDS,
    )
    axes_at = lookup_axes(raw.shape, directions.coords, directions.axes, directions.confidence)
    repaired = join_relaxed_branches(directions, scores, eligible, wall_steps=WALL_FILL_ROUNDS)
    existing_joins = realize_endpoint_joins(
        repaired.group_labels, repaired.subcomponents, directions.accepted_joins,
    )

    if relaxed_growth:
        print(f"  Measuring widths for {np.count_nonzero(repaired.group_labels):,} directional and bridge voxels",
              flush=True)
    groups = measure_groups(repaired.group_labels, repaired.subcomponents, scores, axes_at)
    passing_ids = [row["id"] for row in groups if row["passed"]]
    passing_labels = np.where(np.isin(repaired.group_labels, passing_ids), repaired.group_labels, 0)
    eligible &= (repaired.group_labels == 0) | (passing_labels != 0)

    fine_evidence = None
    local_gap_evidence = None
    if fine_gap_repair:
        fine_evidence = FineGapEvidence(
            raw, landmarks, raw_curvature_scale, indices[tissue], contrast_percentile=GROWTH_CONTRAST_PERCENTILE,
        )

        def local_gap_evidence(box):
            fine_scores, fine_eligible = fine_evidence(box)
            allowed = (repaired.group_labels[box] == 0) | (passing_labels[box] != 0)
            return fine_scores, fine_eligible & allowed

    anchored = anchor_vessels(
        passing_labels, directions.coords, directions.axes, directions.confidence, scores, eligible,
        fine_gap_evidence=local_gap_evidence,
    )
    final_labels = anchored.group_labels
    subcomponents = repaired.subcomponents
    attachment_joins = []
    for join in anchored.attachments:
        a, b = tuple(join["a"]), tuple(join["b"])
        receiving_section = subcomponents[b]
        bridge = np.asarray(join["bridge_voxels"], dtype=np.intp).reshape(-1, 3)
        subcomponents[tuple(bridge.T)] = receiving_section
        attachment_joins.append({
            **join, "source_group": join["from"], "target_group": join["to"],
            "from": int(subcomponents[a]), "to": int(receiving_section),
        })

    subcomponents[final_labels == 0] = 0
    initial_groups = directions.group_labels
    bridge_mask = (final_labels != 0) & (initial_groups == 0)
    relaxed_branch_joins = repaired.joins
    joins = []
    for join in attachment_joins + relaxed_branch_joins + existing_joins:
        a_group = int(final_labels[tuple(join["a"])])
        b_group = int(final_labels[tuple(join["b"])])
        if a_group and a_group == b_group:
            joins.append({**join, "group": a_group})

    seed_voxels = int(seeds.sum())
    support_voxels = int(support.sum())
    passing_voxels = int(np.count_nonzero(passing_labels))
    del scores, eligible, support, seeds, seed_candidates, passing_labels
    del directions, repaired, axes_at, local_gap_evidence

    endpoint_mask = None
    final_contacts = anchored.contacts
    if endpoint_growth:
        endpoint_mask, endpoint_report = extend_interior_branches(
            raw, final_labels, landmarks, raw_curvature_scale,
            minimum_score=ENDPOINT_HESSIAN_THRESHOLD, subcomponents=subcomponents,
        )
        final_contacts = boundary_contacts(final_labels)
    regions, final_groups, groups_to_final = describe_output(
        final_labels, subcomponents, initial_groups, final_contacts, endpoint_mask,
    )

    report = {
        "shape_slice_y_x": list(raw.shape), "wall_steps": WALL_FILL_ROUNDS,
        "normalization_landmarks": asdict(landmarks), "contrast_gaussian_sigma": BACKGROUND_SIGMA,
        "seed": {"intensity_raw": seed_raw, "intensity_normalized": seed_normalized,
                 "contrast": seed_contrast, "hessian_score": seed_score, "voxels": seed_voxels},
        "growth": {"intensity_raw": growth_raw, "contrast_percentile": growth_percentile,
                   "contrast": growth_contrast, "hessian_score": growth_score, "voxels": support_voxels},
        "hessian_scales_slice_y_x": SCALES, "raw_curvature_scale": raw_curvature_scale,
        "directional_voxels": int(np.count_nonzero(initial_groups)),
        "group_score_cutoff": GROUP_SCORE_CUTOFF, "groups": groups,
        "passing_groups": len(passing_ids), "passing_voxels": passing_voxels,
        "relaxed_branch_settings": {
            "maximum_gap_voxels": BRANCH_DISTANCE,
            "maximum_tip_angle_degrees": BRANCH_TIP_ANGLE,
            "maximum_axis_angle_degrees": BRANCH_AXIS_ANGLE,
            "minimum_bridge_score": BRANCH_MINIMUM_SCORE,
            "bridge_radius_voxels": BRIDGE_TUBE_RADIUS,
            "maximum_bridge_stretch": BRIDGE_MAXIMUM_STRETCH,
        },
        "relaxed_branch_joins": relaxed_branch_joins,
        "boundary_anchoring": {
            "settings": BOUNDARY_SETTINGS,
            "contacts": anchored.contacts,
            "attachments": anchored.attachments,
            "unattached": anchored.rejected,
            "source_group_to_final": groups_to_final,
        },
        "final_groups": final_groups,
        "final_group_count": len(final_groups),
        "final_voxels": int(np.count_nonzero(final_labels)),
        "bridge_voxels": int(np.count_nonzero(bridge_mask)),
    }
    if relaxed_growth:
        report["seed"]["contrast_percentile"] = RELAXED_SEED_CONTRAST_PERCENTILE
        report["seed"]["requires_growth_support"] = True
        report["growth"]["eligible_voxels"] = eligible_count
        report["intensity_cutoff_reduction_tissue_sigma"] = RELAXED_INTENSITY_OFFSET_SIGMA
    if fine_evidence is not None:
        report["boundary_anchoring"]["fine_gap_repair"] = {
            "evidence": fine_evidence.settings,
            "join": FINE_GAP_SETTINGS,
        }
    if endpoint_growth:
        report["endpoint_growth"] = endpoint_report
        report["final_boundary_contacts"] = final_contacts
    review = {"subcomponents": regions, "joins": joins, "boundary_contacts": final_contacts}
    return VesselSegmentation(final_labels, subcomponents, bridge_mask, report, review, endpoint_mask)


def run_case(
    case_id: str, input_dir: Path, output_dir: Path, *,
    fine_gap_repair: bool = DEFAULT_FINE_GAP_REPAIR, relaxed_growth: bool = False,
    endpoint_growth: bool = True,
) -> None:
    raw_path = input_dir / f"{case_id}_input.npy"
    raw = np.load(raw_path, mmap_mode="r", allow_pickle=False)
    repair = " with fine-scale gap repair" if fine_gap_repair else ""
    growth = " and relaxed growth gates" if relaxed_growth else ""
    print(f"Segmenting {case_id} with {WALL_FILL_ROUNDS} wall-fill rounds and slice boundary review{repair}{growth}",
          flush=True)
    result = segment_volume(raw, RAW_CURVATURE_SCALE[case_id], fine_gap_repair=fine_gap_repair,
                            relaxed_growth=relaxed_growth, endpoint_growth=endpoint_growth)
    report = {"case_id": case_id, **result.report, "reference_coverage": reference_coverage(raw_path, result.group_labels)}
    label_arrays = {"group_labels": result.group_labels}
    if result.endpoint_growth_mask is not None:
        label_arrays["endpoint_growth_mask"] = result.endpoint_growth_mask
        if report["reference_coverage"] is not None:
            added_coverage = reference_coverage(raw_path, result.endpoint_growth_mask)
            report["endpoint_growth"]["added_reference_voxels"] = added_coverage["covered_reference_voxels"]

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".building-", dir=output_dir) as scratch:
        staging = Path(scratch)
        np.save(staging / f"{case_id}_vessel_mask.npy", (result.group_labels != 0).astype(np.uint8), allow_pickle=False)
        np.savez_compressed(staging / f"{case_id}_vessel_groups.npz", **label_arrays)
        write_segmentation_viewer(staging / f"{case_id}_vessels_3d.html", case_id, raw, result.subcomponents,
                                  extension_mask=result.bridge_mask, direction_review=result.review,
                                  endpoint_growth_mask=result.endpoint_growth_mask)
        with (staging / f"{case_id}_boundary_contacts.csv").open("w", newline="", encoding="utf-8") as stream:
            contacts = csv.writer(stream)
            contacts.writerow(("group", "side", "slice", "y", "x", "patch_voxels"))
            for contact in result.review["boundary_contacts"]:
                contacts.writerow((
                    contact["group"], contact["side"], *contact["coordinate_slice_y_x"], contact["voxels"],
                ))
        summary = staging / f"{case_id}_vessel_segmentation.json"
        summary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for path in staging.iterdir():
            if path != summary:
                path.replace(output_dir / path.name)
        summary.replace(output_dir / summary.name)
    print(f"{case_id}: {report['final_group_count']} anchored groups, {report['final_voxels']:,} voxels in {output_dir}",
          flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=RAW_CURVATURE_SCALE, action="append", help="Select a sample. Defaults to both.")
    parser.add_argument("--input-dir", type=Path, default=DATA_DIR, help="Directory containing the original *_input.npy scans.")
    parser.add_argument("--output-dir", type=Path, help="Save to this directory instead of the default for the selected run.")
    parser.add_argument("--fine-gap-repair", action=argparse.BooleanOptionalAction, default=DEFAULT_FINE_GAP_REPAIR,
                        help="Use fine-scale boundary gap repair (enabled by default). Disabling it saves a control run.")
    parser.add_argument("--relaxed-growth", action="store_true",
                        help="Run the 0.10 Hessian growth experiment with relaxed intensity and contrast gates.")
    parser.add_argument("--endpoint-growth", action=argparse.BooleanOptionalAction,
                        help="Extend interior vessel tips (enabled by default for the standard run).")
    args = parser.parse_args()
    endpoint_growth = args.endpoint_growth
    if endpoint_growth is None:
        endpoint_growth = args.fine_gap_repair and not args.relaxed_growth
    output_dir = args.output_dir
    if output_dir is None:
        if args.relaxed_growth:
            output_dir = RELAXED_GROWTH_OUTPUT_DIR
        elif not args.fine_gap_repair:
            output_dir = CONTROL_OUTPUT_DIR
        else:
            output_dir = FINAL_OUTPUT_DIR if endpoint_growth else BOUNDARY_OUTPUT_DIR
    for case_id in dict.fromkeys(args.case or RAW_CURVATURE_SCALE):
        run_case(case_id, args.input_dir, output_dir / case_id,
                 fine_gap_repair=args.fine_gap_repair, relaxed_growth=args.relaxed_growth,
                 endpoint_growth=endpoint_growth)


if __name__ == "__main__":
    main()
