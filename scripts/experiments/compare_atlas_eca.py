"""Register unlabeled segmented vessels to UBA167 and export artery candidates."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np

from scripts.experiments.atlas_vessel_labels import AMBIGUOUS, UNKNOWN, label_vessels
from scripts.experiments.register_vessel_atlas import atlas_union, fit_geometry, sample_channels
from scripts.project_paths import ROOT
from scripts.segment_vessels import FINAL_OUTPUT_DIR


ATLAS_PATH = ROOT / "data" / "atlas" / "UBA167" / "UBA167.nii.gz"
OUTPUT_PATH = ROOT / "outputs" / "atlas_vessel_labels"
# The release channel order follows Dunås et al., Table 1. Array indices are zero-based.
CHANNEL_NAMES = (
    "Right ICA", "Left ICA", "Basilar artery", "Right VA", "Left VA",
    "Right PCA", "Left PCA", "Right proximal MCA", "Left proximal MCA",
    "Right proximal ACA", "Left proximal ACA", "Distal ACA", "Right PCoA",
    "Left PCoA", "Right distal MCA", "Left distal MCA",
)
LATERALITY_PAIRS = (
    (0, 1, 19, "ICA"), (3, 4, 20, "VA"), (5, 6, 21, "PCA"),
    (7, 8, 22, "Proximal MCA"), (9, 10, 23, "Proximal ACA"),
    (12, 13, 24, "PCoA"), (14, 15, 25, "Distal MCA"),
)
MIN_FORWARD_SCORE = 0.15
MIN_REVERSE_SCORE = 0.55


def open_atlas(path):
    image = nib.load(str(path), keep_file_open=True)
    if image.shape != (320, 320, 320, 16) or nib.aff2axcodes(image.affine) != ("L", "A", "S"):
        raise ValueError("Expected the original 16-channel UBA167 NIfTI release.")
    return image


def read_transform(path):
    matrix = np.asarray(json.loads(path.read_text(encoding="utf-8")), dtype=float)
    if (matrix.shape != (4, 4) or not np.all(np.isfinite(matrix))
            or not np.allclose(matrix[3], [0, 0, 0, 1]) or abs(np.linalg.det(matrix[:3, :3])) < 1e-9):
        raise ValueError("Expected an invertible JSON 4×4 native (slice, y, x) to MNI (x, y, z) affine.")
    return matrix


def register_case(case, image, registration_field, args, staging, provided):
    source = args.segmentation_dir / case / f"{case}_vessel_groups.npz"
    with np.load(source, allow_pickle=False) as archive:
        groups = archive["group_labels"]
    if groups.ndim != 3 or not groups.size or groups.dtype.kind not in "ui" or (groups.dtype.kind == "i" and groups.min() < 0):
        raise ValueError(f"{case}: expected a three-dimensional array of nonnegative integer vessel labels.")
    support = groups > 0
    points = np.argwhere(support)
    if not len(points):
        raise ValueError(f"{case}: the vessel segmentation is empty.")
    retain_laterality = provided is not None or args.handedness is not None
    pairs = () if retain_laterality else LATERALITY_PAIRS
    qc = {
        "case": case, "native_shape_zyx": groups.shape,
        "atlas_probability_cutoff": args.cutoff,
        "patient_laterality_from_input_geometry": retain_laterality,
    }
    if provided is None:
        # Limit the prior to shared axial acquisition geometry, with no case-specific anchors.
        long_dimension = max(groups.shape[1:])
        pixel_bounds = args.pixel_size_range or (150 / long_dimension, 280 / long_dimension)
        signs = (args.handedness,) if args.handedness is not None else (1, -1)
        hypotheses = fit_geometry(support, registration_field, pixel_bounds, args.slice_spacing_range,
                                  args.superior_z_range, signs)
        for pose in hypotheses:
            pose["passes_geometry_screen"] = (pose["held_out_forward"] >= MIN_FORWARD_SCORE
                                              and pose["reverse"] >= MIN_REVERSE_SCORE)
        eligible = [pose for pose in hypotheses if pose["passes_geometry_screen"]]
        weak_fit = not eligible
        best = (eligible or hypotheses)[0]
        retained = [pose for pose in eligible if pose["score"] >= best["score"] - args.pose_score_tolerance] or [best]
        transforms = [pose["native_zyx_to_mni_xyz"] for pose in retained]
        qc.update(registration="estimated_from_unlabeled_vessels", pixel_size_range_mm=pixel_bounds,
                  slice_spacing_range_mm=args.slice_spacing_range, superior_z_range_mm=args.superior_z_range,
                  estimate_has_weak_geometry_agreement=weak_fit,
                  minimum_held_out_forward_score=MIN_FORWARD_SCORE, minimum_reverse_score=MIN_REVERSE_SCORE,
                  pose_score_tolerance=args.pose_score_tolerance, retained_pose_count=len(retained),
                  hypotheses=[{**pose, "retained": any(pose is candidate for candidate in retained),
                               "native_zyx_to_mni_xyz": pose["native_zyx_to_mni_xyz"].tolist()}
                              for pose in hypotheses])
    else:
        transforms = [provided]
        weak_fit = False
        qc.update(registration="provided_native_to_mni_affine", retained_pose_count=1)
    qc["native_zyx_to_mni_xyz"] = transforms[0].tolist()

    probabilities, *alternatives = sample_channels(image, points, transforms)
    labeled, rows, evidence = label_vessels(groups, points, probabilities, CHANNEL_NAMES, alternatives,
                                           args.cutoff, laterality_pairs=pairs, registration_accepted=not weak_fit)
    target = staging / case
    target.mkdir()
    np.save(target / f"{case}_artery_labels.npy", labeled, allow_pickle=False)
    np.savez_compressed(target / "atlas_voxel_evidence.npz", native_zyx=points.astype(np.int32),
                        mni_xyz=nib.affines.apply_affine(transforms[0], points).astype(np.float32),
                        atlas_probabilities=probabilities, **evidence)
    with (target / "groups.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    label_names = {0: "Background", AMBIGUOUS: "Ambiguous", UNKNOWN: "Unknown / off-atlas"}
    label_names.update(enumerate(CHANNEL_NAMES, 1))
    label_names.update({code: f"{name} (side unresolved)" for _, _, code, name in pairs})
    codes, counts = np.unique(evidence["final_class"], return_counts=True)
    qc.update(label_codes=label_names, label_voxel_counts={int(code): int(n) for code, n in zip(codes, counts, strict=True)},
              direct_channel_cutoff_counts=dict(zip(CHANNEL_NAMES, (probabilities >= args.cutoff).sum(axis=0).tolist(), strict=True)))
    (target / "registration_qc.json").write_text(json.dumps(qc, indent=2) + "\n", encoding="utf-8")
    print(f"{case}: " + ", ".join(f"{label_names[int(code)]} {count:,}" for code, count in zip(codes, counts, strict=True)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", type=Path, default=ATLAS_PATH)
    parser.add_argument("--segmentation-dir", type=Path, default=FINAL_OUTPUT_DIR)
    parser.add_argument("--case", action="append", help="Case ID. Repeat for multiple cases. Default: discover cases.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--pixel-size-range", type=float, nargs=2, metavar=("MIN", "MAX"))
    parser.add_argument("--slice-spacing-range", type=float, nargs=2, default=(0.45, 1.60), metavar=("MIN", "MAX"))
    parser.add_argument("--superior-z-range", type=float, nargs=2, default=(-90, 65), metavar=("MIN", "MAX"))
    parser.add_argument("--handedness", type=int, choices=(-1, 1),
                        help="Known native x to MNI x direction for axial arrays. Only supply with verified acquisition geometry.")
    parser.add_argument("--transform", type=Path, help="JSON native (slice, y, x) to MNI (x, y, z) 4×4 affine for one case.")
    parser.add_argument("--cutoff", type=float, default=0.05)
    parser.add_argument("--pose-score-tolerance", type=float, default=0.025,
                        help="Maximum validation score gap for a screened pose to enter label consensus.")
    args = parser.parse_args()
    if args.case:
        cases = list(dict.fromkeys(args.case))
    else:
        cases = sorted(path.parent.name for path in args.segmentation_dir.glob("*/*_vessel_groups.npz")
                       if path.name == f"{path.parent.name}_vessel_groups.npz")
    if not cases:
        parser.error("No vessel group archives found under --segmentation-dir.")
    if args.transform and (len(cases) != 1 or args.handedness is not None):
        parser.error("--transform requires a single case and supplies its own handedness.")
    for limits in (args.pixel_size_range, args.slice_spacing_range):
        if limits is not None and not 0 < limits[0] < limits[1] < np.inf:
            parser.error("Spacing bounds must be positive, finite, and increasing.")
    if not (-np.inf < args.superior_z_range[0] < args.superior_z_range[1] < np.inf and 0 < args.cutoff <= 1):
        parser.error("Expected finite increasing depth bounds and cutoff in (0, 1].")
    if not 0 <= args.pose_score_tolerance < np.inf:
        parser.error("Pose score tolerance must be finite and nonnegative.")

    image = open_atlas(args.atlas)
    print(f"Reading {len(CHANNEL_NAMES)} UBA167 atlas channels.", flush=True)
    provided = read_transform(args.transform) if args.transform else None
    registration_field = atlas_union(image) if provided is None else None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".building-", dir=args.output_dir) as temp:
        staging = Path(temp)
        for case in cases:
            print(f"Registering case {case}.", flush=True)
            register_case(case, image, registration_field, args, staging, provided)
        for path in staging.glob("*/*"):
            target = args.output_dir / path.relative_to(staging)
            target.parent.mkdir(parents=True, exist_ok=True)
            path.replace(target)


if __name__ == "__main__":
    main()
