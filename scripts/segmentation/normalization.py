"""Landmark calibration, intensity normalization, and local contrast."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage, signal


SAMPLE_SIZE = 1_000_000
SAMPLE_SEED = 0
BACKGROUND_PERCENTILES = (0.1, 35)
TISSUE_PERCENTILES = (55, 99.5)
BRIGHT_PERCENTILE = 99.9
HISTOGRAM_SIGMA = 2
BACKGROUND_BINS = 128
TISSUE_BINS = 384
MIN_TISSUE_PROMINENCE = 0.10
BACKGROUND_SIGMA = 8  # In-plane voxel units
GROW_TISSUE_WIDTHS = 3
SEED_TISSUE_WIDTHS = 5
SEED_BRIGHT_FRACTION = 0.30
CONTRAST_PERCENTILES = (95, 99)
CONNECTIVITY_RANKS = {6: 1, 18: 2, 26: 3}


@dataclass(frozen=True)
class Landmarks:
    background: float
    tissue: float
    bright: float
    tissue_sigma: float

    @property
    def bright_span(self) -> float:
        return self.bright - self.tissue

    def normalize(self, values):
        """Map ordered landmarks to 0, 1 and 2, extrapolating at both ends."""
        below = (values - self.background) / (self.tissue - self.background)
        above = 1 + (values - self.tissue) / self.bright_span
        return np.where(values < self.tissue, below, above)


@dataclass(frozen=True)
class Cutoffs:
    grow_intensity_raw: float
    seed_intensity_raw: float
    grow_intensity_normalized: float
    seed_intensity_normalized: float
    grow_contrast: float
    seed_contrast: float


def smooth_histogram(values: np.ndarray, percentiles: tuple, bins: int):
    low, high = np.percentile(values, percentiles)
    if low >= high:
        raise ValueError(f"Histogram window {percentiles} has no intensity spread.")
    counts, edges = np.histogram(values, bins=bins, range=(low, high))
    centers = edges[:-1] + np.diff(edges) / 2
    smoothed = ndimage.gaussian_filter1d(counts.astype(np.float64), HISTOGRAM_SIGMA)
    return centers, smoothed


def estimate_landmarks(sample: np.ndarray) -> Landmarks:
    # Exact-zero padding is excluded from calibration and retained in the volume.
    values = sample[sample != 0]
    if values.size < 1_000:
        raise ValueError("Landmark calibration requires at least 1,000 nonzero sampled voxels.")

    centers, counts = smooth_histogram(values, BACKGROUND_PERCENTILES, BACKGROUND_BINS)
    mode = int(np.argmax(counts))
    if mode in (0, counts.size - 1):
        raise ValueError("The background mode falls on the boundary of its histogram window.")
    background = float(centers[mode])

    centers, counts = smooth_histogram(values, TISSUE_PERCENTILES, TISSUE_BINS)
    peaks, properties = signal.find_peaks(counts, prominence=0)
    if not peaks.size:
        raise ValueError("Could not locate a tissue mode in the calibration window.")
    prominence = properties["prominences"]
    best = int(np.argmax(prominence))
    mode = peaks[best]
    if prominence[best] < MIN_TISSUE_PROMINENCE * counts[mode]:
        raise ValueError("The tissue-mode prominence is too low for automatic calibration.")
    tissue = float(centers[mode])
    half_height = counts[mode] / 2
    crossings = np.flatnonzero(counts[mode + 1:] <= half_height)
    if not crossings.size:
        raise ValueError("Could not locate the tissue peak's upper half-height crossing.")
    right = mode + 1 + crossings[0]
    half_width = np.interp(
        half_height, counts[right - 1:right + 1][::-1], centers[right - 1:right + 1][::-1]
    ) - tissue
    tissue_sigma = float(half_width / np.sqrt(2 * np.log(2)))
    bright = float(np.percentile(values, BRIGHT_PERCENTILE))
    if not (background < tissue < bright and tissue_sigma > 0):
        raise ValueError("The estimated landmarks or tissue width are invalid.")
    return Landmarks(background, tissue, bright, tissue_sigma)


def local_contrast(plane: np.ndarray, landmarks: Landmarks, sigma: float) -> np.ndarray:
    # Affine scaling commutes with Gaussian smoothing.
    upper_scale = (plane - landmarks.tissue) / landmarks.bright_span
    return upper_scale - ndimage.gaussian_filter(upper_scale, sigma, mode="reflect")


def measure_volumes(raw: np.ndarray, landmarks: Landmarks) -> tuple[np.ndarray, np.ndarray]:
    normalized = np.empty(raw.shape, dtype=np.float32)
    contrast = np.empty_like(normalized)
    for index, raw_plane in enumerate(raw):
        plane = raw_plane.astype(np.float64)
        normalized[index] = landmarks.normalize(plane)
        contrast[index] = local_contrast(plane, landmarks, BACKGROUND_SIGMA)
    return normalized, contrast


def estimate_cutoffs(landmarks: Landmarks, tissue_contrast: np.ndarray) -> Cutoffs:
    if tissue_contrast.size < 1_000:
        raise ValueError("Contrast calibration requires at least 1,000 tissue-band samples.")
    grow_contrast, seed_contrast = map(float, np.percentile(tissue_contrast, CONTRAST_PERCENTILES))
    if not 0 < grow_contrast < seed_contrast:
        raise ValueError("The contrast quantiles do not define ordered positive cutoffs.")
    grow = landmarks.tissue + GROW_TISSUE_WIDTHS * landmarks.tissue_sigma
    seed = landmarks.tissue + max(
        SEED_TISSUE_WIDTHS * landmarks.tissue_sigma, SEED_BRIGHT_FRACTION * landmarks.bright_span
    )
    return Cutoffs(grow, seed, float(landmarks.normalize(grow)), float(landmarks.normalize(seed)),
                   grow_contrast, seed_contrast)


def reference_coverage(raw_path: Path, labels: np.ndarray) -> dict | None:
    path = raw_path.with_name(raw_path.name.removesuffix("_input.npy") + "_eca_mask.npy")
    if not path.is_file():
        return None
    reference = np.load(path, mmap_mode="r", allow_pickle=False)
    if reference.shape != labels.shape or reference.dtype != np.uint8 or reference.max() > 1:
        raise ValueError(f"Expected a matching binary uint8 reference in {path.name}.")
    marked = reference == 1
    total = int(marked.sum())
    selected = int(np.count_nonzero(labels[marked]))
    return {"reference_voxels": total, "covered_reference_voxels": selected,
            "coverage": selected / total if total else None}


def calibration_indices(volume_size: int, sample_size: int, seed: int) -> np.ndarray:
    if volume_size <= sample_size:
        return np.arange(volume_size)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(volume_size, sample_size, replace=False, shuffle=False))
