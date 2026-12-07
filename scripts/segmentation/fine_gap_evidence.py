"""Measure local fine-scale vesselness for boundary gap candidates."""

from functools import cached_property

import numpy as np

from scripts.segmentation.hessian_vesselness import candidate_vesselness
from scripts.segmentation.normalization import Landmarks, local_contrast


FINE_HESSIAN_SCALES = ((0.35, 0.60, 0.60), (0.45, 0.75, 0.75), (0.50, 0.90, 0.90))
FINE_CONTRAST_SIGMA = 2.0


class FineGapEvidence:
    """Rescore candidate boxes with fine Hessian scales and a narrower contrast gate."""

    def __init__(self, raw: np.ndarray, landmarks: Landmarks, raw_curvature_scale: float,
                 tissue_indices: np.ndarray, *, contrast_percentile: float):
        self.raw = raw
        self.landmarks = landmarks
        self.raw_curvature_scale = raw_curvature_scale
        self.tissue_indices = tissue_indices
        self.contrast_percentile = float(contrast_percentile)

    @cached_property
    def contrast_cutoff(self) -> float:
        """Calibrate the tighter contrast gate on the original tissue sample."""
        z, y, x = np.unravel_index(self.tissue_indices, self.raw.shape)
        measured = np.empty(z.shape, dtype=np.float32)
        for plane in np.unique(z):
            sampled = z == plane
            contrast = local_contrast(self.raw[plane].astype(np.float64), self.landmarks, FINE_CONTRAST_SIGMA)
            measured[sampled] = contrast[y[sampled], x[sampled]]
        return float(np.percentile(measured, self.contrast_percentile))

    @property
    def settings(self) -> dict:
        return {
            "hessian_scales_slice_y_x": FINE_HESSIAN_SCALES,
            "contrast_gaussian_sigma_in_plane": FINE_CONTRAST_SIGMA,
            "contrast_percentile": self.contrast_percentile,
            "contrast_cutoff": self.contrast_cutoff,
        }

    def __call__(self, box: tuple[slice, slice, slice]) -> tuple[np.ndarray, np.ndarray]:
        """Return vesselness and intensity/contrast eligibility in the requested box."""
        # The filters truncate Gaussians at four sigma. Hessian differences sample one further voxel.
        hessian_halo = np.ceil(4 * np.max(FINE_HESSIAN_SCALES, axis=0)).astype(int) + 1
        contrast_halo = (0, int(np.ceil(4 * FINE_CONTRAST_SIGMA)), int(np.ceil(4 * FINE_CONTRAST_SIGMA)))
        halo = np.maximum(hessian_halo, contrast_halo)
        padded_box = tuple(slice(max(0, s.start - n), min(size, s.stop + n))
                           for s, n, size in zip(box, halo, self.raw.shape, strict=True))
        inner = tuple(slice(s.start - enlarged.start, s.stop - enlarged.start)
                      for s, enlarged in zip(box, padded_box, strict=True))
        raw = self.raw[padded_box]
        contrast = np.stack([
            local_contrast(plane.astype(np.float64), self.landmarks, FINE_CONTRAST_SIGMA)[inner[1:]]
            for plane in raw[inner[0]]
        ]).astype(np.float32)
        eligible = (raw[inner] >= self.landmarks.tissue) & (contrast >= self.contrast_cutoff)
        padded_eligibility = np.zeros(raw.shape, dtype=bool)
        padded_eligibility[inner] = eligible
        scores = candidate_vesselness(raw, padded_eligibility, self.landmarks, self.raw_curvature_scale,
                                       scales=FINE_HESSIAN_SCALES)
        return scores[inner].copy(), eligible
