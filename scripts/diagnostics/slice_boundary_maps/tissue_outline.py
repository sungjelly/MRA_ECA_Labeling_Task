"""Estimate the visible external tissue footprint on an axial MRA slice."""

import numpy as np
from scipy import ndimage
from skimage.morphology import isotropic_closing


def outer_tissue_mask(plane: np.ndarray, *, closing_radius: int = 5) -> np.ndarray:
    """Return a filled mask in the same pixel coordinates as the source slice."""
    intensity = np.asarray(plane, dtype=np.float64)
    if intensity.ndim != 2 or not intensity.size or not np.isfinite(intensity).all():
        raise ValueError("The tissue outline requires a finite, nonempty 2D image.")

    smoothed = ndimage.gaussian_filter(intensity, sigma=1.5)
    background, tissue = np.percentile(smoothed, (10, 85))
    if tissue <= background:
        raise ValueError("The tissue outline requires contrast between tissue and background.")
    foreground = smoothed > background + 0.34 * (tissue - background)

    # Bridge narrow interruptions in the outer edge while preserving the image crop.
    padding = closing_radius + 2
    padded = np.pad(foreground, padding, mode="edge")
    closed = isotropic_closing(padded, closing_radius)[padding:-padding, padding:-padding]
    labels, number = ndimage.label(closed, structure=np.ones((3, 3), dtype=bool))
    if number == 0:
        raise ValueError("The tissue outline threshold produced an empty footprint.")
    areas = np.bincount(labels.ravel())
    largest = 1 + np.argmax(areas[1:])
    return ndimage.binary_fill_holes(labels == largest)
