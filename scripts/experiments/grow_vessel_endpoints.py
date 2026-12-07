"""Reproduce the 0.10 Hessian endpoint-growth experiment."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.project_paths import DATA_DIR, OUTPUT_DIR
from scripts.segment_vessels import BOUNDARY_OUTPUT_DIR
from scripts.segmentation.endpoint_growth import extend_interior_branches
from scripts.segmentation.hessian_vesselness import RAW_CURVATURE_SCALE
from scripts.segmentation.normalization import Landmarks, reference_coverage
from scripts.viewers.make_segmentation_viewer import write_segmentation_viewer


HESSIAN_THRESHOLD = 0.10
EXPERIMENT_DIR = OUTPUT_DIR / "endpoint_growth_hessian_0_10"


def run_case(case, input_dir, segmentation_dir, output_dir):
    raw_path = input_dir / f"{case}_input.npy"
    raw = np.load(raw_path, mmap_mode="r", allow_pickle=False)
    source = segmentation_dir / case
    with np.load(source / f"{case}_vessel_groups.npz", allow_pickle=False) as archive:
        if "endpoint_growth_mask" in archive:
            raise ValueError("The experiment requires a boundary-connected mask before endpoint growth.")
        labels = archive["group_labels"]
    baseline = json.loads((source / f"{case}_vessel_segmentation.json").read_text(encoding="utf-8"))
    if raw.shape != labels.shape or np.count_nonzero(labels) != baseline["final_voxels"]:
        raise ValueError(f"The scan, group labels, and boundary-connected report disagree for {case}.")

    landmarks = Landmarks(**baseline["normalization_landmarks"])
    added, growth = extend_interior_branches(
        raw, labels, landmarks, RAW_CURVATURE_SCALE[case], minimum_score=HESSIAN_THRESHOLD,
    )
    report = {
        "case_id": case,
        "shape_slice_y_x": list(raw.shape),
        **growth,
        "reference_coverage_before": baseline["reference_coverage"],
        "reference_coverage": reference_coverage(raw_path, labels),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".building-", dir=output_dir) as scratch:
        staging = Path(scratch)
        np.save(staging / f"{case}_vessel_mask.npy", (labels != 0).astype(np.uint8), allow_pickle=False)
        np.savez_compressed(staging / f"{case}_vessel_groups.npz", group_labels=labels, endpoint_growth_mask=added)
        write_segmentation_viewer(staging / f"{case}_vessels_3d.html", case, raw, labels, extension_mask=added)
        summary = staging / f"{case}_endpoint_growth.json"
        summary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for path in staging.iterdir():
            if path != summary:
                path.replace(output_dir / path.name)
        summary.replace(output_dir / summary.name)
    print(f"{case}: {growth['added_voxels']:,} added voxels in {output_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=RAW_CURVATURE_SCALE, action="append", help="Select a sample. Defaults to both.")
    parser.add_argument("--input-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--segmentation-dir", type=Path, default=BOUNDARY_OUTPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=EXPERIMENT_DIR)
    args = parser.parse_args()
    if args.output_dir.resolve() == args.segmentation_dir.resolve():
        parser.error("Save the experiment in a separate output directory.")
    for case in dict.fromkeys(args.case or RAW_CURVATURE_SCALE):
        run_case(case, args.input_dir, args.segmentation_dir, args.output_dir / case)


if __name__ == "__main__":
    main()
