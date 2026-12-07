"""Build a multiscale Hessian score map under relaxed MRA growth gates."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.project_paths import DATA_DIR, OUTPUT_DIR, ROOT
from scripts.segmentation.hessian_vesselness import RAW_CURVATURE_SCALE, SCALES, candidate_vesselness
from scripts.segmentation.normalization import Landmarks, calibration_indices, local_contrast


def relaxed_candidates(raw: np.ndarray, calibration: dict, landmarks: Landmarks,
                       intensity_widths: float, contrast_percentile: float) -> tuple[np.ndarray, dict]:
    rules = calibration["rules"]
    indices = calibration_indices(raw.size, rules["sample_size"], rules["sample_seed"])
    sample = raw.flat[indices].astype(np.float64)
    tissue_band = (sample != 0) & (np.abs(sample - landmarks.tissue) <= landmarks.tissue_sigma)
    if np.count_nonzero(tissue_band) < 1_000:
        raise ValueError("Contrast calibration requires at least 1,000 tissue-band samples.")

    contrast = np.empty(raw.shape, dtype=np.float32)
    for index, plane in enumerate(raw):
        contrast[index] = local_contrast(plane.astype(np.float64), landmarks,
                                         rules["in_plane_gaussian_sigma_voxels"])
    contrast_cutoff = float(np.percentile(contrast.flat[indices[tissue_band]], contrast_percentile))
    intensity_cutoff = landmarks.tissue + intensity_widths * landmarks.tissue_sigma
    eligible = (raw >= intensity_cutoff) & (contrast >= contrast_cutoff)
    gates = {
        "intensity_cutoff_raw": intensity_cutoff,
        "intensity_cutoff_normalized": float(landmarks.normalize(intensity_cutoff)),
        "intensity_tissue_widths": intensity_widths,
        "contrast_cutoff": contrast_cutoff,
        "contrast_tissue_percentile": contrast_percentile,
        "baseline_intensity_raw": calibration["cutoffs"]["grow_intensity_raw"],
        "baseline_contrast": calibration["cutoffs"]["grow_contrast"],
        "baseline_eligible_voxels": calibration["result"]["support_voxels"],
    }
    return eligible, gates


def run(case_id: str, intensity_widths: float, contrast_percentile: float, output_dir: Path) -> None:
    from scripts.viewers.make_hessian_score_viewer import write_hessian_score_viewer

    calibration_path = OUTPUT_DIR / "baseline" / case_id / f"{case_id}_calibration.json"
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    raw = np.load(DATA_DIR / f"{case_id}_input.npy", mmap_mode="r", allow_pickle=False)
    if (raw.shape != tuple(calibration["shape_slice_y_x"]) or raw.dtype.kind not in "fui"
            or not all(np.isfinite(plane).all() for plane in raw)):
        raise ValueError(f"Expected a finite 3D input matching the baseline calibration for {case_id}.")
    landmarks = Landmarks(**calibration["landmarks"])
    eligible, gates = relaxed_candidates(raw, calibration, landmarks, intensity_widths, contrast_percentile)
    count = int(eligible.sum())
    print(f"{case_id}: {count:,} eligible voxels of {raw.size:,}", flush=True)
    raw_curvature_scale = RAW_CURVATURE_SCALE[case_id]
    scores = candidate_vesselness(raw, eligible, landmarks, raw_curvature_scale)
    positive = scores[scores > 0]
    details = {
        "case_id": case_id,
        "baseline_calibration": calibration_path.relative_to(ROOT).as_posix(),
        "shape_slice_y_x": raw.shape,
        **gates,
        "gaussian_scales_slice_y_x": SCALES,
        "curvature_scale_raw": raw_curvature_scale,
        "curvature_scale_bright_span_units": raw_curvature_scale / landmarks.bright_span,
        "score_rule": "Maximum Frangi bright-tube shape times curvature attenuation over the Gaussian scales",
        "eligible_voxels": count,
        "eligible_fraction": count / raw.size,
        "zero_score_eligible_voxels": count - positive.size,
        "positive_score_voxels": positive.size,
        "maximum_score": float(positive.max(initial=0)),
        "positive_score_p50_p90_p99": np.percentile(positive, [50, 90, 99]).tolist() if positive.size else [],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".building-", dir=output_dir) as work:
        staging = Path(work)
        np.savez_compressed(staging / f"{case_id}_hessian_scores.npz", scores=scores, eligible=eligible)
        write_hessian_score_viewer(staging / f"{case_id}_hessian_scores_3d.html", case_id, raw, scores,
                                   eligible, metadata=details)
        report = staging / f"{case_id}_hessian_settings.json"
        report.write_text(json.dumps(details, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for path in staging.iterdir():
            if path != report:
                path.replace(output_dir / path.name)
        report.replace(output_dir / report.name)
    print(f"Saved map and scores in {output_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=RAW_CURVATURE_SCALE, default="709850")
    parser.add_argument("--intensity-widths", type=float, default=0,
                        help="Raw intensity cutoff as a number of tissue widths above the tissue mode.")
    parser.add_argument("--contrast-percentile", type=float, default=85,
                        help="Local contrast cutoff as a percentile of the baseline tissue band.")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if not np.isfinite(args.intensity_widths) or not 0 <= args.contrast_percentile <= 100:
        parser.error("Use a finite intensity width and a contrast percentile from 0 to 100.")
    run(args.case, args.intensity_widths, args.contrast_percentile,
        args.output_dir or OUTPUT_DIR / "hessian_scores" / args.case)


if __name__ == "__main__":
    main()
