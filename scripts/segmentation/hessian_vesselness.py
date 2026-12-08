"""Shared sampled Hessian and bright-tube measurements for MRA volumes."""

from itertools import combinations_with_replacement

import numpy as np
from scipy import ndimage

from scripts.segmentation.normalization import Landmarks


SCALES = ((0.60, 1.0, 1.0), (0.85, 1.4, 1.4), (1.35, 2.4, 2.4), (2.25, 4.0, 4.0), (3.4, 6.0, 6.0))
CURVATURE_SIGMA_MULTIPLIER = 0.9
BATCH_SIZE = 100_000


AXIS_STEPS = np.eye(3, dtype=np.intp)
HESSIAN_PAIRS = tuple(combinations_with_replacement(range(3), 2))


def estimate_raw_curvature_scale(raw: np.ndarray) -> float:
    """Estimate the curvature scale from the population spread of nonzero intensities."""
    count = 0
    reference = 0.0
    mean = 0.0
    squared_deviations = 0.0
    for plane in raw:
        values = plane[plane != 0].astype(np.float64, copy=False)
        plane_count = values.size
        if plane_count == 0:
            continue
        if count == 0:
            reference = values[0]
        values -= reference
        plane_mean = float(values.mean())
        values -= plane_mean

        # Combine slice variances, including the differences between slice means.
        combined_count = count + plane_count
        mean_shift = plane_mean - mean
        squared_deviations += float(np.dot(values, values)) + mean_shift**2 * count * plane_count / combined_count
        mean += mean_shift * (plane_count / combined_count)
        count = combined_count

    if count == 0:
        raise ValueError("Cannot estimate the Hessian curvature scale from an all-zero scan.")
    curvature = CURVATURE_SIGMA_MULTIPLIER * np.sqrt(squared_deviations / count)
    if not np.isfinite(curvature) or curvature <= 0:
        raise ValueError("Nonzero scan intensities must have a finite, positive standard deviation.")
    return float(curvature)


def smoothed_hessian_input(volume: np.ndarray, scale: tuple, *, mode: str) -> np.ndarray:
    smoothed = ndimage.gaussian_filter(volume, scale, mode=mode)
    return np.pad(smoothed, 1, mode="edge")


def sampled_hessian(padded: np.ndarray, points: tuple, scale: tuple) -> np.ndarray:
    """Take scale-normalized second differences at the requested coordinates."""
    center = tuple(axis + 1 for axis in points)
    center_values = padded[center]
    hessian = np.empty((center_values.size, 3, 3), dtype=np.float32)

    def sample(offset: np.ndarray) -> np.ndarray:
        return padded[tuple(axis + step for axis, step in zip(center, offset, strict=True))]

    for first, second in HESSIAN_PAIRS:
        step_a, step_b = AXIS_STEPS[first], AXIS_STEPS[second]
        if first == second:
            difference = sample(step_a) + sample(-step_a) - 2 * center_values
        else:
            difference = (sample(step_a + step_b) - sample(step_a - step_b)
                          - sample(step_b - step_a) + sample(-step_a - step_b)) / 4
        hessian[:, first, second] = hessian[:, second, first] = difference * scale[first] * scale[second]
    return hessian


def bright_tube_response(hessian: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return Frangi shape response and curvature norm as separate measurements."""
    eigenvalues = np.linalg.eigvalsh(hessian)
    ordered = np.take_along_axis(eigenvalues, np.argsort(np.abs(eigenvalues), axis=-1), axis=-1)
    return tube_response_from_ordered_eigenvalues(ordered)


def tube_response_from_ordered_eigenvalues(ordered: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    axial, cross_a, cross_b = ordered.T
    response = np.zeros_like(axial)
    bright = (cross_a < 0) & (cross_b < 0)
    tiny = np.finfo(np.float32).tiny
    roundness = np.abs(cross_a[bright]) / np.maximum(np.abs(cross_b[bright]), tiny)
    axial_ratio_sq = axial[bright]**2 / np.maximum(np.abs(cross_a[bright] * cross_b[bright]), tiny)
    response[bright] = -np.expm1(-2 * roundness**2) * np.exp(-2 * axial_ratio_sq)
    return response, np.linalg.norm(ordered, axis=-1)


def candidate_vesselness(raw: np.ndarray, eligible: np.ndarray, landmarks: Landmarks,
                         raw_curvature_scale: float, *, scales: tuple = SCALES) -> np.ndarray:
    """Smooth the original signal and evaluate Hessians only at eligible locations."""
    points = np.nonzero(eligible)
    count = points[0].size
    scores = np.zeros(raw.shape, dtype=np.float32)
    if count == 0:
        return scores
    intensity = (raw.astype(np.float32) - landmarks.tissue) / landmarks.bright_span
    strength_scale = raw_curvature_scale / landmarks.bright_span

    for scale in scales:
        print(f"Scoring Gaussian scale {scale}", flush=True)
        padded = smoothed_hessian_input(intensity, scale, mode="nearest")
        for start in range(0, count, BATCH_SIZE):
            stop = min(start + BATCH_SIZE, count)
            batch = tuple(axis[start:stop] for axis in points)
            shape, curvature = bright_tube_response(sampled_hessian(padded, batch, scale))
            response = shape * -np.expm1(-2 * (curvature / strength_scale)**2)
            scores[batch] = np.maximum(scores[batch], response)
        del padded
    return scores
