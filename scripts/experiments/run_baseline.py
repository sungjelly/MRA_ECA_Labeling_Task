"""Normalize raw MRA volumes and label vessel candidates by binary propagation."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage

from scripts.diagnostics.plot_baseline_diagnostics import write_diagnostics
from scripts.project_paths import DATA_DIR, NORMALIZED_DIR, OUTPUT_DIR
from scripts.segmentation.normalization import (
    BACKGROUND_BINS, BACKGROUND_PERCENTILES, BACKGROUND_SIGMA, BRIGHT_PERCENTILE,
    CONNECTIVITY_RANKS, CONTRAST_PERCENTILES, GROW_TISSUE_WIDTHS, HISTOGRAM_SIGMA,
    MIN_TISSUE_PROMINENCE, SAMPLE_SEED, SAMPLE_SIZE, SEED_BRIGHT_FRACTION, SEED_TISSUE_WIDTHS,
    TISSUE_BINS, TISSUE_PERCENTILES, Cutoffs, calibration_indices, estimate_cutoffs,
    estimate_landmarks, measure_volumes, reference_coverage,
)
from scripts.viewers.make_segmentation_viewer import write_segmentation_viewer


CASES_PER_FIGURE = 4


def propagate_components(
    normalized: np.ndarray, contrast: np.ndarray, cutoffs: Cutoffs, connectivity: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    support = (normalized >= cutoffs.grow_intensity_normalized) & (contrast >= cutoffs.grow_contrast)
    seeds = (normalized >= cutoffs.seed_intensity_normalized) & (contrast >= cutoffs.seed_contrast)
    return label_seeded_components(seeds, support, connectivity)


def label_seeded_components(
    seeds: np.ndarray, support: np.ndarray, connectivity: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Grow a seed subset of the support, then number components by decreasing size."""
    neighbors = ndimage.generate_binary_structure(3, CONNECTIVITY_RANKS[connectivity])
    grown = ndimage.binary_propagation(seeds, structure=neighbors, mask=support)
    components, count = ndimage.label(grown, structure=neighbors)
    sizes = np.bincount(components[grown], minlength=count + 1)
    order = np.argsort(-sizes[1:], kind="stable") + 1
    dtype = np.uint16 if count <= np.iinfo(np.uint16).max else np.uint32
    remap = np.zeros(count + 1, dtype=dtype)
    remap[order] = np.arange(1, count + 1, dtype=dtype)
    counts = {"seed_voxels": int(seeds.sum()), "support_voxels": int(support.sum()),
              "selected_voxels": int(grown.sum())}
    return remap[components], sizes[order], counts


def write_components(path: Path, labels: np.ndarray, sizes: np.ndarray) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("component_id", "voxel_count", "slice_min", "slice_max", "y_min", "y_max",
                         "x_min", "x_max"))
        for index, (size, box) in enumerate(zip(sizes, ndimage.find_objects(labels), strict=True), 1):
            limits = [value for axis in box for value in (axis.start, axis.stop - 1)]
            writer.writerow((index, size, *limits))


def run_case(raw_path: Path, output_root: Path, connectivity: int) -> dict:
    case_id = raw_path.name.removesuffix("_input.npy")
    print(f"Calibrating and segmenting {case_id}", flush=True)
    raw = np.load(raw_path, mmap_mode="r", allow_pickle=False)
    if (raw.ndim != 3 or not raw.size or raw.dtype.kind not in "uif"
            or not all(np.isfinite(plane).all() for plane in raw)):
        raise ValueError(f"Expected a nonempty, finite (slice, y, x) volume in {raw_path.name}.")

    indices = calibration_indices(raw.size, SAMPLE_SIZE, SAMPLE_SEED)
    raw_sample = raw.flat[indices].astype(np.float64)
    landmarks = estimate_landmarks(raw_sample)
    normalized, contrast = measure_volumes(raw, landmarks)
    tissue_band = (raw_sample != 0) & (np.abs(raw_sample - landmarks.tissue) <= landmarks.tissue_sigma)
    tissue_contrast = contrast.flat[indices[tissue_band]]
    cutoffs = estimate_cutoffs(landmarks, tissue_contrast)
    labels, sizes, counts = propagate_components(normalized, contrast, cutoffs, connectivity)
    del contrast

    settings = {
        "case_id": case_id,
        "input_file": raw_path.name,
        "shape_slice_y_x": list(raw.shape),
        "rules": {
            "sample_seed": SAMPLE_SEED,
            "sample_size": SAMPLE_SIZE,
            "background_percentiles": BACKGROUND_PERCENTILES,
            "background_histogram_bins": BACKGROUND_BINS,
            "tissue_percentiles": TISSUE_PERCENTILES,
            "tissue_histogram_bins": TISSUE_BINS,
            "histogram_smoothing_bins": HISTOGRAM_SIGMA,
            "minimum_relative_tissue_prominence": MIN_TISSUE_PROMINENCE,
            "bright_percentile": BRIGHT_PERCENTILE,
            "in_plane_gaussian_sigma_voxels": BACKGROUND_SIGMA,
            "growth_intensity_tissue_widths": GROW_TISSUE_WIDTHS,
            "seed_intensity_tissue_widths": SEED_TISSUE_WIDTHS,
            "seed_intensity_bright_fraction_floor": SEED_BRIGHT_FRACTION,
            "tissue_contrast_band_widths_on_each_side": 1,
            "growth_and_seed_tissue_contrast_percentiles": CONTRAST_PERCENTILES,
            "connectivity_neighbors": connectivity,
        },
        "landmarks": asdict(landmarks),
        "cutoffs": asdict(cutoffs),
        "calibration_samples": {"total": raw_sample.size, "nonzero": int(np.count_nonzero(raw_sample)),
                                "tissue_contrast": tissue_contrast.size},
        "result": {**counts, "component_count": sizes.size,
                   "largest_component_voxels": int(sizes[0]) if sizes.size else 0},
        "reference_coverage": reference_coverage(raw_path, labels),
    }

    case_dir = output_root / case_id
    normalized_dir = NORMALIZED_DIR if output_root.resolve() == (OUTPUT_DIR / "baseline").resolve() else case_dir
    normalized_path = normalized_dir / f"{case_id}_normalized.npy"
    case_dir.mkdir(parents=True, exist_ok=True)
    normalized_dir.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(prefix=".building-", dir=case_dir) as scratch,
        TemporaryDirectory(prefix=".building-", dir=normalized_dir) as normalized_scratch,
    ):
        staging = Path(scratch)
        staged_normalized = Path(normalized_scratch) / normalized_path.name
        np.save(staged_normalized, normalized, allow_pickle=False)
        np.save(staging / f"{case_id}_vessel_labels.npy", labels, allow_pickle=False)
        write_components(staging / f"{case_id}_components.csv", labels, sizes)
        write_segmentation_viewer(staging / f"{case_id}_segmented_mip.html", case_id, raw, labels)
        calibration = staging / f"{case_id}_calibration.json"
        calibration.write_text(json.dumps(settings, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for path in sorted(staging.iterdir()):
            if path == calibration:
                continue
            path.replace(case_dir / path.name)
        staged_normalized.replace(normalized_path)
        calibration.replace(case_dir / calibration.name)

    print(f"{case_id}: {sizes.size:,} components, {counts['selected_voxels']:,} voxels in {case_dir}",
          flush=True)
    return {"case_id": case_id, "raw_sample": raw_sample,
            "normalized_sample": landmarks.normalize(raw_sample), "tissue_contrast": tissue_contrast,
            "landmarks": settings["landmarks"], "cutoffs": settings["cutoffs"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DATA_DIR, help="Directory of *_input.npy files.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "baseline")
    parser.add_argument("--case", action="append", help="Select a case. Repeat to select multiple cases.")
    parser.add_argument("--connectivity", type=int, choices=CONNECTIVITY_RANKS, default=26)
    args = parser.parse_args()

    files = {}
    for path in sorted(args.input_dir.glob("*_input.npy")):
        case_id = path.name.removesuffix("_input.npy")
        if case_id in ("", ".", "..") or not path.is_file():
            parser.error(f"Invalid case input: {path}.")
        files[case_id] = path
    cases = list(dict.fromkeys(args.case or files))
    if not cases:
        parser.error(f"No *_input.npy files in {args.input_dir}.")
    missing = [case for case in cases if case not in files]
    if missing:
        parser.error(f"Unknown case(s) in {args.input_dir}: {', '.join(missing)}.")

    for start in range(0, len(cases), CASES_PER_FIGURE):
        diagnostics = []
        for case in cases[start:start + CASES_PER_FIGURE]:
            try:
                diagnostics.append(run_case(files[case], args.output_dir, args.connectivity))
            except ValueError as error:
                parser.exit(1, f"Case {case}: {error}\n")
        name = "normalization_diagnostics.png"
        if len(cases) > CASES_PER_FIGURE:
            name = f"normalization_diagnostics_{1 + start // CASES_PER_FIGURE:03d}.png"
        elif args.case:
            name = "normalization_" + "_".join(cases) + ".png"
        write_diagnostics(args.output_dir / name, diagnostics)


if __name__ == "__main__":
    main()
