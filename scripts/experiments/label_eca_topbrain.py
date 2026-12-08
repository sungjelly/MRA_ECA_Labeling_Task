"""Transfer TopBrain v1 MRA ECA-family annotations to native vessel groups."""

import argparse
import base64
import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from scripts.experiments.register_topbrain import fit_subject, target_anchors
from scripts.project_paths import DATA_DIR, ROOT
from scripts.segment_vessels import FINAL_OUTPUT_DIR
from scripts.viewers.make_3d_previews import encode_volume, load_template, write_viewer_html


SOURCE = "https://zenodo.org/records/21972006"
LABEL_MAP = "https://topbrain2025.grand-challenge.org/data/"
V1_MRA_FOLDER = "labelsTr_topbrain_v1_mr"
ATLAS_DIR = ROOT / "data" / "atlas" / "TopBrain" / V1_MRA_FOLDER
OUTPUT_DIR = ROOT / "outputs" / "topbrain_eca"
ANCHOR_GROUPS = {"12869": ((1, 2), (3, 4)), "709850": ((1, 3), (2, 5))}
ANCHOR_FIRST_SLICE = {"12869": 0, "709850": 40}
TRUNK_CODES = (35, 36)
ECA_CODES = tuple(range(35, 43))
MIN_TEMPLATES = 5
MAX_TEMPLATES = 15
MAX_HELD_OUT_MEAN_MM = 5.0
MAX_HELD_OUT_TRACK_MM = 7.5
MIN_HELD_OUT_TRACK_COVERAGE = 0.70
MAX_ECA_DISTANCE_MM = 4.0
MIN_ECA_LEAD_MM = 0.75
VOTE_FRACTION = 0.30
MIN_ECA_VOTES = 3
MIN_COMPONENT_SIZE = 20


def template_votes(image, labels, points, matrix, slice_range):
    """Compare ECA and competing annotation distances in physical millimeters."""
    query = nib.affines.apply_affine(matrix, points)
    ijk = nib.affines.apply_affine(np.linalg.inv(image.affine), query)
    first, last = slice_range
    covered = (points[:, 0] >= first) & (points[:, 0] <= last)
    covered &= np.all((ijk >= -0.5) & (ijk < np.asarray(labels.shape) - 0.5), axis=1)
    positives = np.argwhere(labels >= ECA_CODES[0])
    competitors = np.argwhere((labels > 0) & (labels < ECA_CODES[0]))
    eca_tree = cKDTree(nib.affines.apply_affine(image.affine, positives))
    other_tree = cKDTree(nib.affines.apply_affine(image.affine, competitors))
    eca_distance, closest = eca_tree.query(query)
    other_distance, _ = other_tree.query(query)
    best_code = labels[tuple(positives[closest].T)]
    eca = covered & (eca_distance <= MAX_ECA_DISTANCE_MM) & (eca_distance + MIN_ECA_LEAD_MM <= other_distance)
    trunk = eca & np.isin(best_code, TRUNK_CODES)
    other = covered & (other_distance <= MAX_ECA_DISTANCE_MM) & (other_distance + MIN_ECA_LEAD_MM <= eca_distance)
    return np.column_stack((covered, eca, trunk, other))


def remove_fragments(volume):
    components, count = ndimage.label(volume, structure=np.ones((3, 3, 3), dtype=bool))
    if count == 0:
        return volume
    sizes = np.bincount(components.ravel())
    keep = sizes >= MIN_COMPONENT_SIZE
    keep[0] = False
    return keep[components]


def agreement(candidate, previous):
    shared = int(np.count_nonzero(candidate & previous))
    a = int(np.count_nonzero(candidate))
    b = int(np.count_nonzero(previous))
    return {"candidate_voxels": a, "comparison_voxels": b, "shared_voxels": shared,
            "candidate_only": a - shared, "comparison_only": b - shared,
            "dice": 2 * shared / (a + b) if a + b else None}


def write_mip(path, case, mask):
    volume = np.load(DATA_DIR / f"{case}_input.npy", mmap_mode="r", allow_pickle=False)
    low, high = map(float, np.percentile(volume, (0.5, 99.99)))
    template = load_template().replace("Supplied ECA mask", "TopBrain ECA candidate mask")
    metadata = {"caseId": f"{case} · TopBrain ECA", "shape": volume.shape,
                "maskVoxelCount": int(mask.sum()), "window": [low, high]}
    encoded_mask = base64.b64encode(gzip.compress(mask.tobytes(), compresslevel=6, mtime=0)).decode("ascii")
    write_viewer_html(template, path, metadata, encode_volume(volume, low, high), encoded_mask)


def read_template_labels(path):
    image = nib.load(path)
    labels = np.asarray(image.dataobj)
    if labels.ndim != 3 or labels.dtype.kind not in "ui" or labels.min() < 0 or labels.max() > ECA_CODES[-1]:
        raise ValueError(f"{path.name} must be a TopBrain v1 MRA integer annotation.")
    if labels.max() <= TRUNK_CODES[-1]:
        raise ValueError(f"{path.name} lacks the expected TopBrain v1 MRA branch classes above code 36.")
    return image, labels


def transfer_case(case, paths, output, make_mip):
    with np.load(FINAL_OUTPUT_DIR / case / f"{case}_vessel_groups.npz", allow_pickle=False) as archive:
        groups = archive["group_labels"]
    points = np.argwhere(groups > 0)
    locations = tuple(points.T)
    point_groups = groups[locations]
    ica_groups, va_groups = ANCHOR_GROUPS[case]
    anchor_ids = (*ica_groups, *va_groups)
    anchors = target_anchors(groups, ica_groups, va_groups, first_slice=ANCHOR_FIRST_SLICE[case])
    pixel_bounds = tuple(field_width / max(groups.shape[1:]) for field_width in (150, 280))
    fits = []
    skipped = []
    for index, path in enumerate(paths, 1):
        image, labels = read_template_labels(path)
        fit = fit_subject(image, labels, anchors, pixel_bounds=pixel_bounds)
        if fit is None:
            skipped.append(path.name)
            print(f"{case} [{index}/{len(paths)}] {path.name}: insufficient ICA/VA tracks", flush=True)
            continue
        fits.append((path, fit))
        print(f"{case} [{index}/{len(paths)}] {path.name}: held-out mean {fit['held_out_mean_mm']:.2f} mm", flush=True)

    fits.sort(key=lambda item: item[1]["score"], reverse=True)
    passing = [path for path, fit in fits
               if fit["held_out_mean_mm"] <= MAX_HELD_OUT_MEAN_MM
               and max(fit["held_out_track_mm"]) <= MAX_HELD_OUT_TRACK_MM
               and min(fit["held_out_track_coverage"]) >= MIN_HELD_OUT_TRACK_COVERAGE]
    selected = set(passing[:MAX_TEMPLATES])
    if len(selected) < MIN_TEMPLATES:
        raise ValueError(f"{case}: only {len(selected)} reference scans passed the alignment criteria "
                         f"(need {MIN_TEMPLATES}).")

    votes = np.zeros((len(points), 4), dtype=np.uint8)
    fit_rows = []
    for path, fit in fits:
        matrix = fit["native_zyx_to_ras_xyz"]
        used = path in selected
        fit_rows.append({"template": path.name, "used": used, **fit})
        if used:
            image, labels = read_template_labels(path)
            votes += template_votes(image, labels, points, matrix, fit["native_covered_slice_range"])

    covered, eca_votes, trunk_votes, other_votes = votes.T
    minimum_votes = max(MIN_ECA_VOTES, int(np.ceil(VOTE_FRACTION * len(selected))))
    supported = (eca_votes >= minimum_votes) & (eca_votes > other_votes)
    protected = np.isin(point_groups, anchor_ids)
    candidate = np.zeros(groups.shape, dtype=bool)
    candidate[locations] = supported & ~protected
    candidate = remove_fragments(candidate)
    final = candidate[locations]
    if not np.any(final):
        raise ValueError(f"{case}: no native voxels passed the TopBrain ECA voting and size rules.")

    group_rows = []
    for group in np.unique(point_groups):
        member = point_groups == group
        group_rows.append({"group": int(group), "voxels": int(member.sum()),
                           "protected_anchor": int(group) in anchor_ids,
                           "eca_vote_rule_voxels": int(np.count_nonzero(supported & member)),
                           "final_eca_voxels": int(np.count_nonzero(final & member)),
                           "median_eca_votes": float(np.median(eca_votes[member])),
                           "mean_coverage_templates": float(covered[member].mean())})

    qc = {
        "case": case,
        "source": {"creator": "TopBrain Challenge Organizers", "title": "TopBrain Challenge Data Release",
                   "url": SOURCE, "version": "v3", "annotations": "labelsTr_topbrain_v1_mr",
                   "label_map": LABEL_MAP, "paper": "https://doi.org/10.64898/2026.05.28.26354312",
                   "topcow_paper": "https://doi.org/10.1056/AIdbp2500994"},
        "eca_labels": {"trunk": TRUNK_CODES, "superficial_temporal": (37, 38), "maxillary": (39, 40),
                       "middle_meningeal": (41, 42)},
        "anchor_groups": {"ICA": ica_groups, "VA": va_groups}, "anchor_first_slice": ANCHOR_FIRST_SLICE[case],
        "template_count": len(paths), "selected_template_count": len(selected), "skipped_templates": skipped,
        "criteria": {"held_out_mean_limit_mm": MAX_HELD_OUT_MEAN_MM,
                     "held_out_worst_track_limit_mm": MAX_HELD_OUT_TRACK_MM,
                     "held_out_min_track_axial_coverage": MIN_HELD_OUT_TRACK_COVERAGE,
                     "distance_limit_mm": MAX_ECA_DISTANCE_MM,
                     "eca_distance_lead_mm": MIN_ECA_LEAD_MM, "vote_fraction_of_all_selected": VOTE_FRACTION,
                     "min_eca_votes": minimum_votes, "min_26_connected_size": MIN_COMPONENT_SIZE},
        "fits": fit_rows, "segmented_vessel_voxels": len(points), "labeled_eca_voxels": int(final.sum()),
        "protected_voxels_excluded_by_design": int(np.count_nonzero(supported & protected)),
        "labeled_voxels_with_any_trunk_vote": int(np.count_nonzero(final & (trunk_votes > 0))),
        "groups": group_rows,
    }
    if case == "12869":
        reference = np.load(DATA_DIR / "12869_eca_mask.npy", allow_pickle=False) > 0
        qc["reference_coverage"] = {"marked": int(reference.sum()), "marked_in_vessel_support": int(reference[locations].sum()),
                                    "marked_selected": int(np.count_nonzero(reference & candidate))}
    else:
        for key, previous_path in {
            "distance_mask_agreement": ROOT / "outputs" / "eca_submission" / f"{case}_eca_mask.npy",
            "uba167_residual_agreement": ROOT / "outputs" / "atlas_eca_comparison" / case / f"{case}_eca_candidate.npy",
        }.items():
            if previous_path.exists():
                previous = np.load(previous_path, allow_pickle=False) > 0
                qc[key] = {"full_volume": agreement(candidate, previous),
                           "vessel_support": agreement(final, previous[locations])}

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".building-", dir=output) as staging:
        directory = Path(staging)
        mask = candidate.astype(np.uint8)
        np.save(directory / f"{case}_eca_mask.npy", mask, allow_pickle=False)
        np.savez_compressed(directory / "topbrain_voxel_evidence.npz", native_zyx=points.astype(np.int32),
                            group=point_groups, coverage_templates=covered, eca_votes=eca_votes,
                            trunk_votes=trunk_votes, other_votes=other_votes, selected=final)
        with (directory / "groups.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(group_rows[0]))
            writer.writeheader()
            writer.writerows(group_rows)
        (directory / "topbrain_qc.json").write_text(json.dumps(qc, indent=2, default=json_value) + "\n", encoding="utf-8")
        if make_mip:
            write_mip(directory / f"{case}_topbrain_eca_mip.html", case, mask)
        for path in directory.iterdir():
            path.replace(output / path.name)
    print(f"{case}: {int(final.sum()):,} ECA-family candidate voxels from {len(selected)} reference scans.", flush=True)


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot encode {type(value).__name__} in ECA QC.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=ANCHOR_GROUPS, default="709850")
    parser.add_argument("--atlas-dir", type=Path, default=ATLAS_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--no-mip", action="store_true", help="Skip the HTML preview")
    args = parser.parse_args()
    label_map_path = args.atlas_dir.parent / "labelmap_jsons" / "labels_topbrain_v1_mr.json"
    if args.atlas_dir.name != V1_MRA_FOLDER or not label_map_path.is_file():
        parser.error(f"Use the release's {V1_MRA_FOLDER} and sibling labelmap_jsons folders.")
    class_codes = json.loads(label_map_path.read_text(encoding="utf-8-sig"))["labels"]
    expected_codes = dict(zip(("R-ECA", "L-ECA", "R-STA", "L-STA", "R-MaxA", "L-MaxA", "R-MMA", "L-MMA"),
                              ECA_CODES, strict=True))
    if any(class_codes.get(name) != code for name, code in expected_codes.items()):
        parser.error(f"Unexpected ECA-family codes in {label_map_path}.")
    paths = sorted(args.atlas_dir.glob("topcow_mr_*.nii.gz"))
    if len(paths) < MIN_TEMPLATES:
        parser.error(f"Expected at least {MIN_TEMPLATES} v1 MRA annotations under {args.atlas_dir}.")
    transfer_case(args.case, paths, args.output_dir / args.case, not args.no_mip)


if __name__ == "__main__":
    main()
