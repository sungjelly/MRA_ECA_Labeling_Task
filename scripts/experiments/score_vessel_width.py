"""Score concatenated vessels using centerline length and width continuity."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage

from scripts.experiments.grow_vessel_directions import focus_rows
from scripts.experiments.score_vessel_groups import DEFAULT_CUTOFF as HESSIAN_GROUP_CUTOFF, measure_groups
from scripts.project_paths import DATA_DIR, OUTPUT_DIR
from scripts.segmentation.vessel_width_profiles import (
    JUMP_ABSOLUTE_WIDTH, JUMP_WIDTH_RATIO, JUMP_WINDOW, PLANE_RESOLUTION, measure_width_profiles,
)
from scripts.segmentation.width_scoring import (
    FULL_COVERAGE, FULL_LENGTH, FULL_LENGTH_DIAMETERS, FULL_ROUNDNESS, JUMP_ALLOWANCE, JUMP_PENALTY,
    group_metrics, lookup_axes,
)
from scripts.viewers.make_segmentation_viewer import write_segmentation_viewer


CASES = ("12869", "709850")
DIRECTIONS_DIR = OUTPUT_DIR / "vessel_directions_contact_first"
DEFAULT_CUTOFF = 0.50


def join_profiles(profiles, joins):
    """Audit two sides of a join only when its widths lie on the same measured branch."""
    results = []
    for join in joins:
        observations = []
        for profile in profiles:
            sides = []
            valid = profile["interior"] & np.isfinite(profile["widths"])
            for endpoint, subcomponent in (("a", "from"), ("b", "to")):
                distances = np.linalg.norm(profile["centers"] - join[endpoint], axis=1)
                local = valid & (profile["subcomponents"] == join[subcomponent]) & (distances <= 4.0)
                if np.count_nonzero(local) >= 2:
                    sides.append((float(distances[local].min()), float(np.median(profile["widths"][local]))))
            if len(sides) == 2:
                (a_distance, a_width), (b_distance, b_width) = sides
                observations.append((a_distance + b_distance, a_width, b_width, profile["branch"]))
        row = {"group": join["group"], "from": join["from"], "to": join["to"], "kind": join["kind"]}
        if observations:
            _, first, second, branch = min(observations)
            ratio = max(first, second) / min(first, second)
            row.update({"measured": True, "branch": branch, "from_width": first, "to_width": second,
                        "width_ratio": ratio,
                        "abrupt": ratio >= JUMP_WIDTH_RATIO and abs(first - second) >= JUMP_ABSOLUTE_WIDTH})
        else:
            row["measured"] = False
        results.append(row)
    return results


def profile_table_row(group, profile, i):
    z, y, x = profile["centers"][i]
    d, aspect, ratio = (profile[key][i] for key in ("widths", "aspects", "ratios"))
    return (group, profile["branch"], profile["distances"][i], z, y, x, profile["subcomponents"][i],
            d if np.isfinite(d) else "", aspect if np.isfinite(aspect) else "", bool(profile["interior"][i]),
            bool(profile["use_axis"][i]), ratio if np.isfinite(ratio) else "", bool(profile["jumps"][i]))


def run(case_id: str, cutoff: float, output_dir: Path, *, directions_dir: Path = DIRECTIONS_DIR) -> None:
    base = directions_dir / case_id
    review = json.loads((base / f"{case_id}_direction_review.json").read_text(encoding="utf-8"))
    with np.load(base / f"{case_id}_direction_labels.npz", allow_pickle=False) as archive:
        groups, subcomponents = archive["group_labels"], archive["subcomponent_labels"]
        axis_lookup = lookup_axes(groups.shape, archive["coordinates_slice_y_x"], archive["axes_slice_y_x"],
                                  archive["axis_confidence"])
    with np.load(OUTPUT_DIR / "hessian_scores" / case_id / f"{case_id}_hessian_scores.npz", allow_pickle=False) as archive:
        scores = archive["scores"]
    old_path = OUTPUT_DIR / "group_vesselness" / case_id / f"{case_id}_group_vesselness.json"
    if directions_dir.resolve() == DIRECTIONS_DIR and old_path.is_file():
        old_rows = json.loads(old_path.read_text(encoding="utf-8"))["groups"]
    else:
        old_rows = measure_groups(groups, scores, HESSIAN_GROUP_CUTOFF)
    old = {row["id"]: row for row in old_rows}
    raw = np.load(DATA_DIR / f"{case_id}_input.npy", mmap_mode="r", allow_pickle=False)
    if not all(volume.shape == raw.shape for volume in (groups, subcomponents, scores)):
        raise ValueError(f"Raw, group, and Hessian score volumes must match for {case_id}.")
    reference_path = DATA_DIR / f"{case_id}_eca_mask.npy"
    reference = np.load(reference_path, mmap_mode="r", allow_pickle=False) if reference_path.is_file() else None

    rows, stations, continuity, jump_reviews = [], [], [], []
    boxes = ndimage.find_objects(groups)
    for group, box in enumerate(boxes, start=1):
        if box is None:
            continue
        origin = np.array([axis.start - 1 for axis in box], dtype=np.intp)
        mask = np.pad(groups[box] == group, 1)
        profiles, lengths = measure_width_profiles(mask, origin, axis_lookup, subcomponents)
        values = scores[box][groups[box] == group]
        previous = old.get(group, {})
        row = {"id": group, "voxels": len(values), **group_metrics(profiles, lengths, values, cutoff),
               "previous_score": previous.get("score"), "previous_passed": previous.get("passed")}
        if reference is not None:
            row["eca_reference_voxels"] = int(np.count_nonzero(reference[box][groups[box] == group]))
        rows.append(row)
        continuity.extend(join_profiles(profiles, [join for join in review["accepted_joins"] if join["group"] == group]))
        for profile in profiles:
            stations.extend(profile_table_row(group, profile, i) for i in range(len(profile["distances"])))
            if np.any(profile["jumps"]):
                pos = int(np.argmax(np.where(profile["jumps"], profile["ratios"], 0)))
                left, right = max(0, pos - 2), min(pos + 2, len(profile["distances"]) - 1)
                ratio = float(profile["ratios"][pos])
                jump_reviews.append({"group": group, "from": int(profile["subcomponents"][left]),
                                     "to": int(profile["subcomponents"][right]), "width_ratio": ratio,
                                     "a": np.rint(profile["centers"][left]).astype(int).tolist(),
                                     "b": np.rint(profile["centers"][right]).astype(int).tolist(), "status": "review",
                                     "label": f"Width change in group #{group}",
                                     "reason": f"The local branch widths differ by a factor of {ratio:.2f}."})

    retained = [row for row in rows if row["passed"]]
    passing = np.where(np.isin(groups, [row["id"] for row in retained]), groups, 0)
    regions = review["subcomponents"]
    mapping = np.zeros(int(subcomponents.max(initial=0)) + 1, dtype=np.int32)
    for region in regions:
        mapping[region["id"]] = region["group"]
    focus = focus_rows(review["focused_interfaces"], subcomponents, mapping)
    wall_steps = review["settings"]["wall_steps"]
    info = {"case_id": case_id, "wall_steps": wall_steps, "cutoff": cutoff, "groups": rows, "passing_groups": len(retained),
            "passing_voxels": int(np.count_nonzero(passing)), "join_widths": continuity,
            "settings": {"plane_grid_voxels": PLANE_RESOLUTION, "jump_window_voxels": JUMP_WINDOW,
                         "jump_width_ratio": JUMP_WIDTH_RATIO, "jump_absolute_width_voxels": JUMP_ABSOLUTE_WIDTH,
                         "full_length_voxels": FULL_LENGTH, "full_length_over_width": FULL_LENGTH_DIAMETERS,
                         "full_roundness": FULL_ROUNDNESS, "full_valid_section_coverage": FULL_COVERAGE,
                         "jump_allowance": JUMP_ALLOWANCE, "jump_penalty": JUMP_PENALTY}}
    if reference is not None:
        info["reference_coverage"] = {"reference_voxels": int(reference.sum()),
                                      "previous_passing_voxels": sum(row["eca_reference_voxels"] for row in rows if row["previous_passed"]),
                                      "new_passing_voxels": sum(row["eca_reference_voxels"] for row in retained)}

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".building-", dir=output_dir) as scratch:
        staging = Path(scratch)
        np.savez_compressed(staging / f"{case_id}_passing_group_labels.npz", group_labels=passing)
        if rows:
            with (staging / f"{case_id}_width_scores.csv").open("w", encoding="utf-8", newline="") as table:
                writer = csv.DictWriter(table, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        with (staging / f"{case_id}_width_profiles.csv").open("w", encoding="utf-8", newline="") as table:
            writer = csv.writer(table)
            writer.writerow(("group", "branch", "arc_length", "slice", "y", "x", "subcomponent", "width", "roundness",
                             "interior", "used_hessian_axis", "local_width_ratio", "abrupt_width_change"))
            writer.writerows(stations)
        jump_reviews.sort(key=lambda row: -row["width_ratio"])
        write_segmentation_viewer(
            staging / f"{case_id}_width_vesselness_3d.html", case_id, raw, subcomponents,
            direction_review={"joins": focus + jump_reviews[:20] + review["accepted_joins"], "subcomponents": regions,
                              "group_vesselness": {"cutoff": cutoff, "groups": rows,
                                                   "subtitle": f"Hessian evidence and centerline geometry · {wall_steps} wall-fill rounds"}},
        )
        summary = staging / f"{case_id}_width_vesselness.json"
        summary.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for path in staging.iterdir():
            if path != summary:
                path.replace(output_dir / path.name)
        summary.replace(output_dir / summary.name)
    print(f"{case_id}: {len(retained)}/{len(rows)} groups passed; {len(stations):,} stations in {output_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, action="append", help="Select a case. Defaults to both scans.")
    parser.add_argument("--cutoff", type=float, default=DEFAULT_CUTOFF)
    parser.add_argument("--directions-dir", type=Path, default=DIRECTIONS_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "vessel_width_scores")
    args = parser.parse_args()
    if not 0 <= args.cutoff <= 1:
        parser.error("The group cutoff must be between zero and one.")
    for case_id in dict.fromkeys(args.case or CASES):
        run(case_id, args.cutoff, args.output_dir / case_id, directions_dir=args.directions_dir)


if __name__ == "__main__":
    main()
