"""Replay direct TopBrain fits to measure named artery votes per native component."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

from scripts.labeling.topbrain_common import (
    ATLAS_DIR, CASES, ECA_CODES, FIT_DIR, MAX_ECA_DISTANCE_MM, MIN_COMPONENT_SUPPORT, MIN_ECA_LEAD_MM,
    MIN_SLICE_SUPPORT, MIN_SLICE_VOXELS, MIN_SUPPORTED_SLICES, read_label_map, read_template_labels,
)
from scripts.project_paths import DATA_DIR, ROOT
from scripts.viewers.render_topbrain_component_labels import (
    render_component_labels, render_vote_distribution, write_component_viewer,
)


OUTPUT_DIR = ROOT / "outputs" / "topbrain_component_votes"
VOTE_THRESHOLD = 3
ECA_FAMILY, MIXED, UNRESOLVED = 253, 254, 255
SPECIAL = {ECA_FAMILY: "ECA family", MIXED: "Mixed", UNRESOLVED: "Unresolved"}
COLORS = {"ICA": "#56c7f6", "VA": "#edb34e", "ECA": "#f06caa", "ECA family": "#f06caa",
          "STA": "#ed88ca", "MaxA": "#ed777b", "MMA": "#f39564", "Mixed": "#ad87e8", "Unresolved": "#aeb9cd"}


@dataclass(frozen=True)
class Case:
    shape: tuple
    points: np.ndarray
    groups: np.ndarray
    components: np.ndarray
    eca_votes: np.ndarray
    other_votes: np.ndarray
    decisions: list
    fits: list


def read_case(directory):
    qc = json.loads((directory / "registration_qc.json").read_text(encoding="utf-8"))
    fits = [row for row in qc["fits"] if row["used"]]
    with np.load(directory / "voxel_evidence.npz", allow_pickle=False) as evidence:
        return Case(tuple(qc["native_shape_zyx"]), evidence["native_zyx"], evidence["group"], evidence["component"],
                    evidence["eca_votes"], evidence["other_votes"], qc["components"], fits)


def artery_families(atlas_dir):
    atlas_codes = read_label_map(atlas_dir)
    families = {}
    for name, code in sorted(atlas_codes.items(), key=lambda item: item[1]):
        if code > 0:
            family = name.removeprefix("R-").removeprefix("L-")
            families.setdefault(family, []).append(code)
    lookup = np.zeros(max(atlas_codes.values()) + 1, dtype=np.uint8)
    for index, codes in enumerate(families.values(), 1):
        lookup[codes] = index
    return families, lookup


def choose_pose_matrices(row):
    return [np.asarray(pose["native_zyx_to_ras_xyz"]) for pose in (row["preferred"], row["other_handedness"])
            if pose["handedness"] in row["handednesses_voting"]]


def vote_pose(points, matrix, geometry, forest):
    """Assign one nearby named family per covered voxel after distance competition."""
    union_tree, codes, trees = forest
    inverse_affine, grid_shape, depth = geometry
    world = nib.affines.apply_affine(matrix, points)
    grid = nib.affines.apply_affine(inverse_affine, world)
    covered = np.all((grid >= -0.5) & (grid < grid_shape - 0.5), axis=1)
    covered &= (world[:, 2] >= depth[0]) & (world[:, 2] <= depth[1])
    maybe = np.flatnonzero(covered)
    distance, closest = union_tree.query(world[maybe], distance_upper_bound=MAX_ECA_DISTANCE_MM + MIN_ECA_LEAD_MM)
    nearby = distance <= MAX_ECA_DISTANCE_MM
    candidates = maybe[nearby]
    leading = codes[closest[nearby]].copy()
    world_candidates = world[candidates]
    cutoff = distance[nearby] + MIN_ECA_LEAD_MM
    for code, tree, low, high in trees:
        contest = ((leading != code) & (leading > 0) & np.all(
            (world_candidates >= low) & (world_candidates <= high), axis=1))
        indices = np.flatnonzero(contest)
        competing, _ = tree.query(world_candidates[indices], distance_upper_bound=MAX_ECA_DISTANCE_MM + MIN_ECA_LEAD_MM)
        leading[indices[competing < cutoff[indices]]] = 0
    result = np.zeros(len(points), dtype=np.uint8)
    result[candidates] = leading
    return result


def template_votes(path, jobs, lookup):
    image, labels = read_template_labels(path)
    ijk = np.column_stack(np.nonzero(labels))
    coordinates = nib.affines.apply_affine(image.affine, ijk)
    codes = lookup[labels[tuple(ijk.T)]]
    radius = MAX_ECA_DISTANCE_MM + MIN_ECA_LEAD_MM
    trees = []
    for code in np.unique(codes):
        member = coordinates[codes == code]
        trees.append((code, cKDTree(member), member.min(axis=0) - radius, member.max(axis=0) + radius))
    geometry = (np.linalg.inv(image.affine), np.asarray(image.shape),
                (coordinates[:, 2].min(), coordinates[:, 2].max()))
    forest = cKDTree(coordinates), codes, trees
    return {case: [vote_pose(points, matrix, geometry, forest) for matrix in matrices]
            for case, points, matrices in jobs}


def component_rows(data, votes, families):
    names = list(families)
    records, distribution = [], []
    at_point = np.zeros(len(data.points), dtype=np.int32)
    strongest = np.argmax(votes, axis=1)
    direct = votes[np.arange(len(votes)), strongest] > VOTE_THRESHOLD
    direct &= np.sum(votes == votes[np.arange(len(votes)), strongest, None], axis=1) == 1
    for index, decision in enumerate(data.decisions, 1):
        group, component = decision["group"], decision["component"]
        member = (data.groups == group) & (data.components == component)
        at_point[member] = index
        component_votes = votes[member, 1:]
        counts = np.count_nonzero(component_votes > VOTE_THRESHOLD, axis=0)
        no_vote = int(np.count_nonzero(np.max(component_votes, axis=1) <= VOTE_THRESHOLD))
        distribution.append(np.append(counts, no_vote))
        tally = component_votes.sum(axis=0)
        rank = sorted(range(len(names)), key=lambda i: (-counts[i], -tally[i]))
        leader, runner = rank[:2]

        family_support = np.bincount(strongest[member & direct], minlength=len(names) + 1)
        winner = int(np.argmax(family_support))
        winner_points = member & direct & (strongest == winner)
        slices = np.bincount(data.points[member, 0], minlength=data.shape[0])
        supported_slices = np.bincount(data.points[winner_points, 0], minlength=data.shape[0])
        repeated = (supported_slices >= MIN_SLICE_VOXELS) & (supported_slices >= MIN_SLICE_SUPPORT * slices)
        support = int(family_support[winner])
        opposing = int(family_support.sum()) - support
        strong = support >= MIN_COMPONENT_SUPPORT * member.sum() and repeated.sum() >= MIN_SUPPORTED_SLICES
        named_eca = winner > 0 and any(code in ECA_CODES for code in families[names[winner - 1]])
        previously_eca = decision["selected"]
        if strong and support > opposing:
            label = winner if named_eca == previously_eca else MIXED
        elif previously_eca:
            label = ECA_FAMILY
        elif (strong and opposing >= support) or decision["decision"] == "Mixed support":
            label = MIXED
        else:
            label = UNRESOLVED

        assignment = SPECIAL[label] if label in SPECIAL else names[label - 1]
        records.append({
            "group": group, "component": component, "voxels": int(member.sum()), "assignment": assignment,
            "status": SPECIAL[label] if label in (MIXED, UNRESOLVED) else "Supported",
            "output_code": label, "leading_label": names[leader] if tally[leader] else "",
            "leading_voxels_gt3": int(counts[leader]), "runner_up_label": names[runner] if tally[runner] else "",
            "runner_up_voxels_gt3": int(counts[runner]), "named_winner_support_voxels": support,
            "competing_winner_support_voxels": opposing, "named_winner_supported_slices": int(repeated.sum()),
            "no_label_gt3_voxels": no_vote, "earlier_eca_component": previously_eca,
            "pooled_eca_voxels_gt3": int(np.count_nonzero((data.eca_votes[member] > VOTE_THRESHOLD)
                                                       & (data.eca_votes[member] > data.other_votes[member]))),
        })
    if np.any(at_point == 0):
        raise ValueError("The component review did not cover the saved native vessel points.")
    return records, np.asarray(distribution), at_point


def write_case(case_id, case, votes, families, output, input_dir):
    names = [*families, "No label >3"]
    rows, counts, component_at_point = component_rows(case, votes, families)
    volume = np.load(input_dir / f"{case_id}_input.npy", mmap_mode="r", allow_pickle=False)
    if volume.shape != case.shape:
        raise ValueError(f"{case_id}: raw MRA shape does not match the saved registration.")
    codes = np.array([0, *(row["output_code"] for row in rows)], dtype=np.uint8)
    labels = np.zeros(case.shape, dtype=np.uint8)
    labels[tuple(case.points.T)] = codes[component_at_point]
    styles = []
    for row in rows:
        assignment = row["assignment"]
        name = f"{row['group']}.{row['component']} · {assignment}"
        if row["status"] != "Supported" and row["leading_voxels_gt3"]:
            name += f" · lead {row['leading_label']}"
        styles.append((name, COLORS.get(assignment, "#77d9ae")))

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".building-", dir=output) as temp:
        staging = Path(temp)
        np.save(staging / f"{case_id}_artery_labels.npy", labels, allow_pickle=False)
        with (staging / "components.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with (staging / "label_distribution.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["group", "component", "component_voxels", "label", "voxels", "percent_of_component"])
            for row, row_counts in zip(rows, counts, strict=True):
                for name, count in zip(names, row_counts, strict=True):
                    writer.writerow([row["group"], row["component"], row["voxels"], name,
                                     int(count), f"{100 * count / row['voxels']:.4f}"])

        spacing = [float(np.median([row["preferred"][axis] for row in case.fits]))
                   for axis in ("slice_mm", "pixel_mm", "pixel_mm")]
        render_vote_distribution(staging / f"{case_id}_vote_distribution.png", case_id, rows, names, counts)
        render_component_labels(staging / f"{case_id}_component_labels.png", case_id, volume, case.points,
                                component_at_point, rows, styles)
        write_component_viewer(staging / f"{case_id}_component_labels_3d.html", case_id, case.shape, spacing, case.points,
                               component_at_point, rows, styles)
        for path in staging.iterdir():
            path.replace(output / path.name)
    print(f"{case_id}: {len(rows)} components, {sum(row['status'] == 'Supported' for row in rows)} supported labels.",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--input-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--fit-dir", type=Path, default=FIT_DIR)
    parser.add_argument("--atlas-dir", type=Path, default=ATLAS_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    families, lookup = artery_families(args.atlas_dir)
    cases = {case: read_case(args.fit_dir / case) for case in args.case}
    jobs = {}
    for case, data in cases.items():
        for row in data.fits:
            jobs.setdefault(args.atlas_dir / row["template"], []).append((case, data.points, choose_pose_matrices(row)))
    votes = {case: np.zeros((len(data.points), len(families) + 1), dtype=np.float32) for case, data in cases.items()}
    print(f"Scoring named artery votes from {len(jobs)} selected TopBrain references.", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = pool.map(template_votes, jobs, jobs.values(), [lookup] * len(jobs))
        for index, (path, batch) in enumerate(zip(jobs, results, strict=True), 1):
            for case, poses in batch.items():
                for voted in poses:
                    accepted = np.flatnonzero(voted)
                    votes[case][accepted, voted[accepted]] += 1 / len(poses)
            print(f"[{index}/{len(jobs)}] {path.name}", flush=True)
    for case, data in cases.items():
        write_case(case, data, votes[case], families, args.output_dir / case, args.input_dir)
    codebook = {str(i): {"name": name, "topbrain_codes": codes} for i, (name, codes) in enumerate(families.items(), 1)}
    codebook["0"] = {"name": "Background", "topbrain_codes": [0]}
    for code, name in SPECIAL.items():
        codebook[str(code)] = {"name": name, "topbrain_codes": list(ECA_CODES) if code == ECA_FAMILY else []}
    (args.output_dir / "label_codes.json").write_text(json.dumps(codebook, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
