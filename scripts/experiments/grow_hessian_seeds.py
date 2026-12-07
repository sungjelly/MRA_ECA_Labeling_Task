"""Apply Hessian seed and growth thresholds to the two baseline MRA scans."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.experiments.run_baseline import label_seeded_components, write_components
from scripts.project_paths import DATA_DIR, NORMALIZED_DIR, OUTPUT_DIR
from scripts.segmentation.normalization import Landmarks, local_contrast, reference_coverage
from scripts.viewers.make_segmentation_viewer import write_segmentation_viewer


CASES = ("12869", "709850")


def baseline_masks(raw, normalized, eligible, scores, calibration, seed_score, growth_score):
    """Use the original intensity/contrast gates and the new Hessian score cuts."""
    landmarks = Landmarks(**calibration["landmarks"])
    cutoffs = calibration["cutoffs"]
    sigma = calibration["rules"]["in_plane_gaussian_sigma_voxels"]
    seeds = np.empty(raw.shape, dtype=bool)
    support = np.empty_like(seeds)
    for index, plane in enumerate(raw):
        contrast = local_contrast(plane.astype(np.float64), landmarks, sigma).astype(np.float32)
        growth_gate = ((normalized[index] >= cutoffs["grow_intensity_normalized"])
                       & (contrast >= cutoffs["grow_contrast"]))
        if np.any(growth_gate & ~eligible[index]):
            raise ValueError("The score map must cover the original baseline growth gate.")
        seeds[index] = ((normalized[index] >= cutoffs["seed_intensity_normalized"])
                        & (contrast >= cutoffs["seed_contrast"]) & (scores[index] >= seed_score))
        support[index] = growth_gate & (scores[index] >= growth_score)
    return seeds, support


def summarize(raw_path, labels, sizes, counts, baseline, branch):
    selected = labels != 0
    summary = {**counts, "component_count": sizes.size,
               "largest_component_voxels": int(sizes[0]) if sizes.size else 0,
               "overlap_with_original_binary_baseline": int(np.count_nonzero(baseline[selected])),
               "reference_coverage": reference_coverage(raw_path, labels)}
    if branch is not None:
        branch_selected = selected[tuple(branch["coordinates_slice_y_x"].T)]
        distal = branch["distance_voxels"] >= 4
        summary["prior_branch_extension"] = {
            "retained": int(branch_selected.sum()), "total": branch_selected.size,
            "distal_retained": int(np.count_nonzero(branch_selected & distal)), "distal_total": int(distal.sum()),
        }
    return summary


def run(case_id: str, seed_score: float, growth_score: float, output_dir: Path) -> None:
    raw_path = DATA_DIR / f"{case_id}_input.npy"
    baseline_dir = OUTPUT_DIR / "baseline" / case_id
    score_dir = OUTPUT_DIR / "hessian_scores" / case_id
    calibration = json.loads((baseline_dir / f"{case_id}_calibration.json").read_text(encoding="utf-8"))
    score_settings = json.loads((score_dir / f"{case_id}_hessian_settings.json").read_text(encoding="utf-8"))
    raw = np.load(raw_path, mmap_mode="r", allow_pickle=False)
    normalized_path = NORMALIZED_DIR / f"{case_id}_normalized.npy"
    if not normalized_path.exists():
        normalized_path = baseline_dir / normalized_path.name
    normalized = np.load(normalized_path, mmap_mode="r", allow_pickle=False)
    baseline = np.load(baseline_dir / f"{case_id}_vessel_labels.npy", mmap_mode="r", allow_pickle=False)
    with np.load(score_dir / f"{case_id}_hessian_scores.npz", allow_pickle=False) as saved:
        eligible, scores = saved["eligible"], saved["scores"]
    if raw.shape != normalized.shape or raw.shape != baseline.shape or raw.shape != eligible.shape or raw.shape != scores.shape:
        raise ValueError(f"The raw scan, baseline, and Hessian arrays must match for case {case_id}.")
    if eligible.dtype != np.bool_ or not np.isfinite(scores).all() or np.any(scores[~eligible]):
        raise ValueError(f"Invalid scored and unscored values for case {case_id}.")
    branch_path = OUTPUT_DIR / "branch_extension" / case_id / f"{case_id}_added_voxels.npz"
    branch = None
    if branch_path.is_file():
        with np.load(branch_path, allow_pickle=False) as source:
            branch = {key: source[key] for key in ("coordinates_slice_y_x", "distance_voxels")}

    print(f"{case_id}: applying seed score {seed_score:.2f} and growth score {growth_score:.2f}", flush=True)
    seeds, baseline_support = baseline_masks(raw, normalized, eligible, scores, calibration, seed_score, growth_score)
    relaxed_support = eligible & (scores >= growth_score)
    if np.any(seeds & ~baseline_support) or np.any(baseline_support & ~relaxed_support):
        raise ValueError("The seed and growth masks must be nested in strictness order.")
    connectivity = calibration["rules"]["connectivity_neighbors"]
    baseline_labels, baseline_sizes, baseline_counts = label_seeded_components(seeds, baseline_support, connectivity)
    relaxed_labels, relaxed_sizes, relaxed_counts = label_seeded_components(seeds, relaxed_support, connectivity)
    additions = (relaxed_labels != 0) & (baseline_labels == 0)
    original_cutoffs = calibration["cutoffs"]
    settings = {
        "case_id": case_id, "connectivity_neighbors": connectivity,
        "seeds": {"intensity_raw": original_cutoffs["seed_intensity_raw"],
                  "contrast": original_cutoffs["seed_contrast"], "hessian_score": seed_score,
                  "voxels": baseline_counts["seed_voxels"]},
        "baseline_growth": {
            "intensity_raw": original_cutoffs["grow_intensity_raw"],
            "contrast": original_cutoffs["grow_contrast"], "hessian_score": growth_score,
            **summarize(raw_path, baseline_labels, baseline_sizes, baseline_counts, baseline, branch),
        },
        "relaxed_growth": {
            "intensity_raw": score_settings["intensity_cutoff_raw"], "contrast": score_settings["contrast_cutoff"],
            "hessian_score": growth_score,
            **summarize(raw_path, relaxed_labels, relaxed_sizes, relaxed_counts, baseline, branch),
        },
        "relaxed_only_voxels": int(additions.sum()),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".building-", dir=output_dir) as staging_dir:
        staging = Path(staging_dir)
        np.savez_compressed(staging / f"{case_id}_hessian_seeded_labels.npz", seeds=seeds,
                            baseline_growth_labels=baseline_labels, relaxed_growth_labels=relaxed_labels)
        write_components(staging / f"{case_id}_baseline_growth_components.csv", baseline_labels, baseline_sizes)
        write_components(staging / f"{case_id}_relaxed_growth_components.csv", relaxed_labels, relaxed_sizes)
        write_segmentation_viewer(
            staging / f"{case_id}_hessian_seeded_3d.html", case_id, raw, relaxed_labels,
            extension_mask=additions,
            growth_comparison={"seedScore": seed_score, "growthScore": growth_score,
                               "seedVoxels": baseline_counts["seed_voxels"],
                               "baselineVoxels": baseline_counts["selected_voxels"],
                               "baselineComponents": baseline_sizes.size},
        )
        report = staging / f"{case_id}_hessian_seeded_settings.json"
        report.write_text(json.dumps(settings, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for path in staging.iterdir():
            if path != report:
                path.replace(output_dir / path.name)
        report.replace(output_dir / report.name)
    print(f"{case_id}: baseline gates {baseline_counts['selected_voxels']:,} voxels, {baseline_sizes.size} components. "
          f"Relaxed gates {relaxed_counts['selected_voxels']:,} voxels, {relaxed_sizes.size} components.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, action="append", help="Select a case. Defaults to both scans.")
    parser.add_argument("--seed-score", type=float, default=0.60)
    parser.add_argument("--growth-score", type=float, default=0.30)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "hessian_seeded")
    args = parser.parse_args()
    if not 0 < args.growth_score <= args.seed_score <= 1:
        parser.error("Score cutoffs must satisfy 0 < growth <= seed <= 1.")
    for case_id in dict.fromkeys(args.case or CASES):
        run(case_id, args.seed_score, args.growth_score, args.output_dir / case_id)


if __name__ == "__main__":
    main()
