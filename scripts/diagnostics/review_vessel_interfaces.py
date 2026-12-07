"""Measure the two interfaces near component 10 in the 709850 growth result."""

import numpy as np
from scipy.spatial import cKDTree

from scripts.segmentation.normalization import local_contrast


REVIEW_PAIRS = ((10, 4), (10, 1))
ENDPOINT_AXIAL_RADIUS = 5.0
ENDPOINT_LATERAL_RADIUS = 2.5


def unsigned_angle(first: np.ndarray, second: np.ndarray) -> float | None:
    """Return the smaller angle between two unoriented axes, in degrees."""
    denominator = np.linalg.norm(first) * np.linalg.norm(second)
    if not np.isfinite(denominator) or denominator <= 0:
        return None
    cosine = np.clip(abs(first @ second) / denominator, 0, 1)
    return float(np.degrees(np.arccos(cosine)))


def endpoint_support(endpoint, other, axis, component):
    """Count occupied voxels in a small cylinder on either side of the endpoint."""
    norm = np.linalg.norm(axis)
    if not np.isfinite(norm) or norm <= 0:
        return None
    direction = axis / norm
    if direction @ (other - endpoint) < 0:
        direction = -direction
    relative = component - endpoint
    axial = relative @ direction
    lateral = np.linalg.norm(relative - axial[:, None] * direction, axis=1)
    local = (np.abs(axial) <= ENDPOINT_AXIAL_RADIUS) & (lateral <= ENDPOINT_LATERAL_RADIUS)
    return {"toward_other": int(np.count_nonzero(local & (axial > 0.7))),
            "away_from_other": int(np.count_nonzero(local & (axial < -0.7)))}


def review_interfaces(raw, prior_labels, score_volume, eligible, coords, axes, confidence,
                      landmarks, sigma) -> list[dict]:
    """Report nearest surfaces and cached image evidence along their straight chord."""
    axis_index = {tuple(int(value) for value in point): row for row, point in enumerate(coords)}
    component_points = {label: np.argwhere(prior_labels == label) for label in (10, 4, 1)}
    contrast_planes = {}

    def sample(coordinate):
        point = tuple(int(value) for value in coordinate)
        z = point[0]
        if z not in contrast_planes:
            contrast_planes[z] = local_contrast(raw[z].astype(np.float64), landmarks, sigma)
        scored = bool(eligible[point])
        return {
            "coordinate_slice_y_x": list(point),
            "previous_label": int(prior_labels[point]),
            "raw_intensity": float(raw[point]),
            "local_contrast": float(contrast_planes[z][point[1:]]),
            "hessian_scored": scored,
            "hessian_score": float(score_volume[point]) if scored else None,
        }

    reports = []
    for first_label, second_label in REVIEW_PAIRS:
        first_points = component_points[first_label]
        second_points = component_points[second_label]
        if not first_points.size or not second_points.size:
            reports.append({"previous_labels": [first_label, second_label], "available": False})
            continue

        distances, nearest = cKDTree(second_points).query(first_points)
        point_index = int(np.argmin(distances))
        first = first_points[point_index]
        second = second_points[nearest[point_index]]
        displacement = second - first
        distance = float(distances[point_index])
        chord = np.rint(np.linspace(first, second, int(np.ceil(2 * distance)) + 1)).astype(np.intp)
        _, unique_indices = np.unique(chord, axis=0, return_index=True)
        chord = chord[np.sort(unique_indices)]

        endpoint_samples = []
        endpoint_axes = []
        for endpoint, other, component in ((first, second, first_points), (second, first, second_points)):
            point = tuple(int(value) for value in endpoint)
            layer = axis_index.get(point)
            axis = axes[layer] if layer is not None else np.zeros(3)
            endpoint_axes.append(axis)
            evidence = sample(endpoint)
            evidence["axis_slice_y_x"] = axis.tolist() if layer is not None else None
            evidence["axis_confidence"] = float(confidence[layer]) if layer is not None else None
            evidence["axis_to_chord_angle_degrees"] = unsigned_angle(axis, displacement)
            evidence["endpoint_support"] = endpoint_support(endpoint, other, axis, component)
            endpoint_samples.append(evidence)

        reports.append({
            "previous_labels": [first_label, second_label],
            "available": True,
            "nearest_distance_voxels": distance,
            "axis_agreement_angle_degrees": unsigned_angle(*endpoint_axes),
            "endpoint_cylinder_radii_voxels": [ENDPOINT_AXIAL_RADIUS, ENDPOINT_LATERAL_RADIUS],
            "endpoints": endpoint_samples,
            "straight_chord_interior_samples": [sample(point) for point in chord[1:-1]],
        })
    return reports
