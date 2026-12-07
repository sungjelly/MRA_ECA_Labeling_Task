"""Grow aligned vessel sections and join direct contacts before endpoint gaps."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.diagnostics.review_vessel_interfaces import review_interfaces
from scripts.project_paths import DATA_DIR, OUTPUT_DIR
from scripts.segmentation.directional_growth import segment_directional_support
from scripts.segmentation.join_vessel_subcomponents import (
    CONTACT_TYPES, FACING_COSINE, MAX_JOIN_GAP, MAX_REVIEW_DISTANCE, MIN_CHORD_SCORE, TIP_NEIGHBORHOOD,
)
from scripts.segmentation.normalization import Landmarks, reference_coverage
from scripts.segmentation.vessel_subcomponents import (
    AXIS_AGREEMENT, MIN_CONFIDENCE, MIN_SECTION_VOXELS, STEP_AGREEMENT, WALL_STEPS,
)
from scripts.viewers.make_segmentation_viewer import write_segmentation_viewer


CASES = ("12869", "709850")


def describe_sections(sections, section_to_group, prior_ids):
    counts = np.bincount(sections, minlength=section_to_group.size)
    rows = []
    for index in np.flatnonzero(section_to_group):
        previous, overlaps = np.unique(prior_ids[sections == index], return_counts=True)
        rows.append({"id": int(index), "group": int(section_to_group[index]), "voxels": int(counts[index]),
                     "prior_relaxed_overlap": {int(i): int(n) for i, n in zip(previous, overlaps, strict=True)}})
    return rows


def focus_rows(focused, sections, section_to_group):
    rows = []
    for item in focused:
        if not item["available"]:
            continue
        first, second = item["previous_labels"]
        a, b = [entry["coordinate_slice_y_x"] for entry in item["endpoints"]]
        from_id, to_id = int(sections[tuple(a)]), int(sections[tuple(b)])
        angle = item["axis_agreement_angle_degrees"]
        axis_info = f"{angle:.0f}° between axes" if angle is not None else "axes unavailable"
        reason = f"{item['nearest_distance_voxels']:.2f} voxels apart, {axis_info}. "
        chord_angles = [entry["axis_to_chord_angle_degrees"] for entry in item["endpoints"]]
        if angle is not None and angle <= 40 and all(value is not None and value <= 40 for value in chord_angles):
            reason += "Facing ends are plausible counterparts. "
            if any((row["hessian_score"] or 0) < MIN_CHORD_SCORE for row in item["straight_chord_interior_samples"]):
                reason += "The scored image does not support the intervening gap."
            else:
                reason += "Review continuity along the intervening image."
        elif angle is None:
            reason += "The local direction evidence is incomplete."
        else:
            reason += "The closer approach is cross-axis. The directions do not support joining these tracks."
        group = int(section_to_group[from_id]) if section_to_group[from_id] == section_to_group[to_id] else 0
        rows.append({"from": from_id, "to": to_id, "a": a, "b": b, "group": group, "status": "review",
                     "label": f"Prior #{first} to #{second}", "reason": reason})
    return rows


def run(case_id: str, output_dir: Path, *, wall_steps: int = WALL_STEPS) -> None:
    raw_path = DATA_DIR / f"{case_id}_input.npy"
    raw = np.load(raw_path, mmap_mode="r", allow_pickle=False)
    baseline_dir = OUTPUT_DIR / "baseline" / case_id
    score_dir = OUTPUT_DIR / "hessian_scores" / case_id
    seeded_dir = OUTPUT_DIR / "hessian_seeded" / case_id
    baseline = json.loads((baseline_dir / f"{case_id}_calibration.json").read_text(encoding="utf-8"))
    map_settings = json.loads((score_dir / f"{case_id}_hessian_settings.json").read_text(encoding="utf-8"))
    seed_settings = json.loads((seeded_dir / f"{case_id}_hessian_seeded_settings.json").read_text(encoding="utf-8"))
    with np.load(score_dir / f"{case_id}_hessian_scores.npz", allow_pickle=False) as archive:
        scores, eligible = archive["scores"], archive["eligible"]
    with np.load(seeded_dir / f"{case_id}_hessian_seeded_labels.npz", allow_pickle=False) as archive:
        seeds, prior = archive["seeds"], archive["relaxed_growth_labels"]
    if not all(volume.shape == raw.shape for volume in (scores, eligible, seeds, prior)):
        raise ValueError(f"The Hessian inputs do not match the raw scan shape for case {case_id}.")

    score_cutoff = seed_settings["relaxed_growth"]["hessian_score"]
    support = eligible & (scores >= score_cutoff)
    if np.any(seeds & ~support):
        raise ValueError(f"The saved seeds do not match the Hessian scoring run for case {case_id}.")
    landmark = Landmarks(**baseline["landmarks"])
    print(f"{case_id}: directional growth over {np.count_nonzero(support):,} eligible voxels", flush=True)
    result = segment_directional_support(
        raw, scores, support, seeds, landmark, scales=map_settings["gaussian_scales_slice_y_x"],
        raw_curvature_scale=map_settings["curvature_scale_raw"], wall_steps=wall_steps,
    )
    points = tuple(result.coords.T)
    sections = result.provisional_sections
    groups = result.group_labels[points]
    retained = groups != 0
    regions = describe_sections(sections, result.section_to_group, prior[points])
    joined, unresolved = result.accepted_joins, result.unresolved_joins

    focused = review_interfaces(raw, prior, scores, eligible, result.coords, result.axes, result.confidence, landmark,
                                baseline["rules"]["in_plane_gaussian_sigma_voxels"]) if case_id == "709850" else []
    focus = focus_rows(focused, result.subcomponents, result.section_to_group)
    direct_joins = sum(decision["kind"] == "direct_contact" for decision in joined)
    gap_joins = len(joined) - direct_joins
    report = {
        "case_id": case_id,
        "seed_score": seed_settings["seeds"]["hessian_score"], "growth_score": score_cutoff,
        "growth_intensity_raw": seed_settings["relaxed_growth"]["intensity_raw"],
        "growth_contrast": seed_settings["relaxed_growth"]["contrast"],
        "settings": {"axis_angle_degrees": float(np.degrees(np.arccos(AXIS_AGREEMENT))),
                     "step_angle_degrees": float(np.degrees(np.arccos(STEP_AGREEMENT))),
                     "minimum_relative_eigengap": MIN_CONFIDENCE, "minimum_section_voxels": MIN_SECTION_VOXELS,
                     "minimum_seeded_section_voxels": 4, "wall_steps": wall_steps,
                     "direct_contact_neighbor_order": CONTACT_TYPES,
                     "tip_neighborhood_voxels": TIP_NEIGHBORHOOD,
                     "endpoint_review_radius_voxels": MAX_REVIEW_DISTANCE,
                     "endpoint_maximum_chord_angle_degrees": float(np.degrees(np.arccos(FACING_COSINE))),
                     "endpoint_join_gap_limit_voxels": MAX_JOIN_GAP, "endpoint_gap_score": MIN_CHORD_SCORE},
        "seed_voxels": int(seeds.sum()), "retained_seed_voxels": int(np.count_nonzero(result.seed_rows & retained)),
        "previous_voxels": int(np.count_nonzero(prior)), "retained_voxels": int(retained.sum()),
        "previous_overlap": int(np.count_nonzero(prior[points][retained])),
        "groups": int(groups.max(initial=0)), "retained_subcomponents": len(regions),
        "provisional_subcomponents": int(sections.max(initial=0)),
        "direct_contact_joins": direct_joins, "endpoint_joins": gap_joins,
        "seeds_outside_provisional_subcomponents": int(np.count_nonzero(result.seed_rows & (sections == 0))),
        "reference_coverage": reference_coverage(raw_path, result.group_labels),
        "subcomponents": regions, "accepted_joins": joined, "unresolved_joins": unresolved,
        "focused_interfaces": focused,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".building-", dir=output_dir) as scratch:
        staging = Path(scratch)
        np.savez_compressed(staging / f"{case_id}_direction_labels.npz", subcomponent_labels=result.subcomponents,
                            group_labels=result.group_labels, coordinates_slice_y_x=result.coords, axes_slice_y_x=result.axes,
                            axis_confidence=result.confidence, winning_scale_index=result.winning_scale,
                            provisional_subcomponent=sections, contact_subcomponent_root=result.contact_sections,
                            seed=result.seed_rows)
        write_segmentation_viewer(
            staging / f"{case_id}_direction_3d.html", case_id, raw, result.subcomponents,
            direction_review={"joins": focus + joined + unresolved[:40], "subcomponents": regions,
                              "subtitle": f"{wall_steps} wall-fill rounds · {direct_joins} direct contact joins · {gap_joins} endpoint joins"},
        )
        settings = staging / f"{case_id}_direction_review.json"
        settings.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for path in staging.iterdir():
            if path != settings:
                path.replace(output_dir / path.name)
        settings.replace(output_dir / settings.name)
    print(f"{case_id}: {report['retained_voxels']:,} voxels, {len(regions)} subcomponents, "
          f"{report['groups']} groups, {len(joined)} joins", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, action="append", help="Select a case. Defaults to both scans.")
    parser.add_argument("--wall-steps", type=int, default=WALL_STEPS)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.wall_steps < 0:
        parser.error("Wall-fill rounds must be nonnegative.")
    output_dir = args.output_dir or OUTPUT_DIR / f"wall_fill_{args.wall_steps}" / "directions"
    for case_id in dict.fromkeys(args.case or CASES):
        run(case_id, output_dir / case_id, wall_steps=args.wall_steps)


if __name__ == "__main__":
    main()
