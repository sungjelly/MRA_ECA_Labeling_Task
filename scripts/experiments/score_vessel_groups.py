"""Screen concatenated vessel groups using whole-group Hessian and spatial evidence."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from scripts.experiments.grow_vessel_directions import focus_rows
from scripts.project_paths import DATA_DIR, OUTPUT_DIR
from scripts.segmentation.vessel_subcomponents import neighbor_edges
from scripts.viewers.make_segmentation_viewer import write_segmentation_viewer


CASES = ("12869", "709850")
DEFAULT_CUTOFF = 0.42
FULL_SUPPORT_SPAN = 20.0
FULL_SUPPORT_DIAMETERS = 4.0
RADIUS_PERCENTILE = 90


def spatial_support(points: np.ndarray, scores: np.ndarray) -> dict:
    """Measure the longest real voxel run, omitting jumps across unfilled joins."""
    offsets = points - points.min(axis=0) + 1
    shape = tuple(int(size) for size in offsets.max(axis=0) + 2)
    sources, targets, weights = [], [], []
    for a, b, step in neighbor_edges(offsets, shape):
        sources.append(a)
        targets.append(b)
        weights.append(np.full(len(a), np.linalg.norm(step), dtype=np.float64))
    graph = csr_matrix((np.concatenate(weights), (np.concatenate(sources), np.concatenate(targets))),
                       shape=(len(points), len(points)))
    piece_count, pieces = connected_components(graph, directed=False)

    longest = -1.0
    longest_piece = np.empty(0, dtype=np.intp)
    for index in range(piece_count):
        members = np.flatnonzero(pieces == index)
        start = members[np.argmax(scores[members])]
        first = dijkstra(graph, directed=False, indices=start)[members]
        far_end = members[np.argmax(first)]
        span = float(dijkstra(graph, directed=False, indices=far_end)[members].max())
        if span > longest or (span == longest and len(members) > len(longest_piece)):
            longest, longest_piece = span, members

    mask = np.zeros(shape, dtype=bool)
    mask[tuple(offsets[longest_piece].T)] = True
    radii = ndimage.distance_transform_edt(mask)[mask]
    diameter = 2 * float(np.percentile(radii, RADIUS_PERCENTILE))
    factor = min(1.0, longest / FULL_SUPPORT_SPAN, longest / (FULL_SUPPORT_DIAMETERS * diameter))
    return {"connected_pieces": piece_count, "longest_run_voxels": len(longest_piece),
            "geodesic_span_voxels": longest, "diameter_proxy_voxels": diameter, "spatial_factor": factor}


def measure_groups(labels: np.ndarray, scores: np.ndarray, cutoff: float,
                   reference: np.ndarray | None = None) -> list[dict]:
    """Compute one score per original group ID and classify the group as a unit."""
    occupied = np.argwhere(labels != 0)
    ids = labels[tuple(occupied.T)]
    rows = []
    for group in np.unique(ids):
        points = occupied[ids == group]
        locations = tuple(points.T)
        values = scores[locations]
        if not np.all(np.isfinite(values) & (values >= 0) & (values <= 1)):
            raise ValueError(f"Non-finite or out-of-range Hessian scores in group {group}.")
        q25, median = map(float, np.percentile(values, [25, 50]))
        shape = spatial_support(points, values)
        evidence = float(np.sqrt(q25 * median))
        score = evidence * shape["spatial_factor"]
        row = {"id": int(group), "score": score, "passed": score >= cutoff, "voxels": len(points),
               "hessian_q25": q25, "hessian_median": median, "hessian_evidence": evidence, **shape}
        if reference is not None:
            row["eca_reference_voxels"] = int(np.count_nonzero(reference[locations]))
        rows.append(row)
    return rows


def run(case_id: str, cutoff: float, output_dir: Path) -> None:
    base = OUTPUT_DIR / "vessel_directions_contact_first" / case_id
    report = json.loads((base / f"{case_id}_direction_review.json").read_text(encoding="utf-8"))
    with np.load(base / f"{case_id}_direction_labels.npz", allow_pickle=False) as saved:
        labels, subcomponents = saved["group_labels"], saved["subcomponent_labels"]
    with np.load(OUTPUT_DIR / "hessian_scores" / case_id / f"{case_id}_hessian_scores.npz",
                 allow_pickle=False) as saved:
        scores, eligible = saved["scores"], saved["eligible"]
    raw = np.load(DATA_DIR / f"{case_id}_input.npy", mmap_mode="r", allow_pickle=False)
    if not all(volume.shape == raw.shape for volume in (labels, subcomponents, scores, eligible)):
        raise ValueError(f"Group, score, and source volumes do not match for {case_id}.")
    if np.any((labels != 0) & ~eligible):
        raise ValueError(f"Some concatenated voxels in {case_id} lack a Hessian score.")
    reference_path = DATA_DIR / f"{case_id}_eca_mask.npy"
    reference = np.load(reference_path, mmap_mode="r", allow_pickle=False) if reference_path.is_file() else None
    if reference is not None and (reference.shape != raw.shape or reference.dtype != np.uint8 or reference.max() > 1):
        raise ValueError(f"Expected a matching binary uint8 reference for {case_id}.")

    rows = measure_groups(labels, scores, cutoff, reference)
    accepted = [row for row in rows if row["passed"]]
    passed_ids = [row["id"] for row in accepted]
    passed_labels = np.where(np.isin(labels, passed_ids), labels, 0)
    regions = report["subcomponents"]
    mapping = np.zeros(int(subcomponents.max(initial=0)) + 1, dtype=np.int32)
    for region in regions:
        mapping[region["id"]] = region["group"]
    if not np.array_equal(mapping[subcomponents], labels):
        raise ValueError(f"Subcomponents and group assignments do not agree for {case_id}.")
    focused = focus_rows(report["focused_interfaces"], subcomponents, mapping)
    info = {"case_id": case_id, "cutoff": cutoff, "full_support_span_voxels": FULL_SUPPORT_SPAN,
            "full_support_span_over_diameter": FULL_SUPPORT_DIAMETERS, "diameter_radius_percentile": RADIUS_PERCENTILE,
            "hessian_evidence": "geometric mean of the 25th percentile and median over the entire group",
            "spatial_evidence": "two-sweep 26-neighbor geodesic span and distance-transform width of its connected piece",
            "total_groups": len(rows), "passing_groups": len(accepted), "total_voxels": sum(row["voxels"] for row in rows),
            "passing_voxels": sum(row["voxels"] for row in accepted), "passing_group_ids": passed_ids,
            "below_cutoff_group_ids": [row["id"] for row in rows if not row["passed"]],
            "groups": rows}
    if reference is not None:
        info["reference_coverage"] = {"reference_voxels": int(reference.sum()),
                                      "before_screening": sum(row["eca_reference_voxels"] for row in rows),
                                      "after_screening": sum(row["eca_reference_voxels"] for row in accepted)}

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".building-", dir=output_dir) as scratch:
        staging = Path(scratch)
        np.savez_compressed(staging / f"{case_id}_passing_group_labels.npz", group_labels=passed_labels)
        if rows:
            with (staging / f"{case_id}_group_scores.csv").open("w", encoding="utf-8", newline="") as table:
                writer = csv.DictWriter(table, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(sorted(rows, key=lambda row: (-row["score"], row["id"])))
        write_segmentation_viewer(
            staging / f"{case_id}_group_vesselness_3d.html", case_id, raw, subcomponents,
            direction_review={"joins": focused + report["accepted_joins"] + report["unresolved_joins"][:40],
                              "subcomponents": regions,
                              "group_vesselness": {"cutoff": cutoff, "groups": rows}},
        )
        summary = staging / f"{case_id}_group_vesselness.json"
        summary.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for path in staging.iterdir():
            if path != summary:
                path.replace(output_dir / path.name)
        summary.replace(output_dir / summary.name)
    print(f"{case_id}: {len(accepted)}/{len(rows)} groups pass, {info['passing_voxels']:,} voxels", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, action="append", help="Select a case. Defaults to both scans.")
    parser.add_argument("--cutoff", type=float, default=DEFAULT_CUTOFF)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "group_vesselness")
    args = parser.parse_args()
    if not 0 <= args.cutoff <= 1:
        parser.error("The group cutoff must be between zero and one.")
    for case_id in dict.fromkeys(args.case or CASES):
        run(case_id, args.cutoff, args.output_dir / case_id)


if __name__ == "__main__":
    main()
