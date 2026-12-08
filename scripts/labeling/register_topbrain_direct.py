"""Register unlabeled native vessel geometry directly to a labeled TopBrain scan."""

from dataclasses import dataclass

import nibabel as nib
import numpy as np
from scipy import ndimage, optimize
from scipy.spatial import cKDTree

CELL_MM = 2.0
FORWARD_SIGMA_MM = 4.0
REVERSE_SIGMA_MM = 4.5
SLICE_BOUNDS = (0.40, 1.50)
YAW_LIMIT = np.deg2rad(25)
POSE_TOLERANCE = 0.015


@dataclass(frozen=True)
class VesselFeatures:
    points: np.ndarray
    weights: np.ndarray


def vessel_features(mask):
    """Sample unlabeled connected cross-sections, with capped size weights."""
    points, weights = [], []
    neighbors = np.ones((3, 3), dtype=bool)
    for z, plane in enumerate(mask):
        patches, n = ndimage.label(plane, structure=neighbors)
        if n == 0:
            continue
        area = np.bincount(patches.ravel())[1:]
        for patch, bounds in enumerate(ndimage.find_objects(patches), 1):
            coordinates = np.argwhere(patches[bounds] == patch)
            # A centroid can fall outside a crescent or two lobes joined by a bridge.
            center = coordinates.mean(axis=0)
            y, x = coordinates[np.argmin(np.sum((coordinates - center) ** 2, axis=1))]
            points.append((z, y + bounds[0].start, x + bounds[1].start))
        weights.extend(np.minimum(np.sqrt(area), 12.0))
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    weights = np.asarray(weights, dtype=float)
    slices, slice_indices = np.unique(points[:, 0], return_inverse=True)
    if len(slices) < 6 or len(points) < 12:
        raise ValueError("Geometry-only registration requires vessel patches on at least six slices.")
    folds = slice_indices % 3 == 1
    return tuple(VesselFeatures(points[subset], weights[subset]) for subset in (~folds, folds))


@dataclass(frozen=True)
class NativeGeometry:
    shape: tuple[int, int, int]
    center: np.ndarray
    training_xyz: np.ndarray
    training_weights: np.ndarray
    held_out_xyz: np.ndarray
    held_out_weights: np.ndarray

    @classmethod
    def from_mask(cls, mask):
        training, held_out = vessel_features(mask)
        center = (np.asarray(mask.shape) - 1) / 2
        train_xyz = (training.points - center)[:, ::-1] * (1, -1, 1)
        check_xyz = (held_out.points - center)[:, ::-1] * (1, -1, 1)
        return cls(mask.shape, center, train_xyz, training.weights, check_xyz, held_out.weights)


@dataclass(frozen=True)
class ReferenceGeometry:
    points: np.ndarray
    codes: np.ndarray
    sampled_points: np.ndarray
    sampled_codes: np.ndarray

    @classmethod
    def from_labels(cls, image, labels):
        ijk = np.column_stack(np.nonzero(labels))
        points = nib.affines.apply_affine(image.affine, ijk)
        codes = labels[tuple(ijk.T)]
        # Sample per class so a small branch sharing a cell with a trunk survives.
        cells = np.column_stack((np.floor(points / CELL_MM).astype(np.int32), codes))
        unique, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
        samples = np.column_stack([np.bincount(inverse, weights=axis) / counts for axis in points.T])
        order = np.argsort(samples[:, 2])
        return cls(points, codes, samples[order], unique[order, -1])


@dataclass(frozen=True)
class DistanceGrid:
    origin: np.ndarray
    step: np.ndarray
    fields: tuple[np.ndarray, ...]

    @classmethod
    def from_points(cls, points, step, padding, metrics, phase=(0, 0, 0)):
        step = np.asarray(step)
        cells = np.rint((points - phase) / step).astype(np.int32)
        lower = cells.min(axis=0) - padding
        upper = cells.max(axis=0) + padding
        background = np.ones(tuple(upper - lower + 1), dtype=bool)
        background[tuple((cells - lower).T)] = False
        fields = tuple(ndimage.distance_transform_edt(background, sampling=step * metric).astype(np.float32)
                       for metric in metrics)
        return cls(lower * step + phase, step, fields)

    def sample(self, points, first=0, fraction=0.0):
        coords = ((points - self.origin) / self.step).T

        def interpolate(index):
            return ndimage.map_coordinates(self.fields[index], coords, order=1, mode="constant",
                                           cval=120, prefilter=False)

        distances = interpolate(first)
        if fraction:
            distances = (1 - fraction) * distances + fraction * interpolate(first + 1)
        return distances


REVERSE_RATIOS = np.array((1.0, 1.6, 2.5, 3.8, 5.6, 8.0))


def native_distance_grid(native):
    return DistanceGrid.from_points(native.training_xyz, (5, 5, 1), (15, 15, 38),
                                    [(1, 1, ratio) for ratio in REVERSE_RATIOS],
                                    phase=(0, 0, native.training_xyz[0, 2] % 1))


def rotation(yaw, handedness):
    cosine, sine = np.cos(yaw), np.sin(yaw)
    return np.array(((handedness * cosine, -sine, 0),
                     (handedness * sine, cosine, 0), (0, 0, 1)))


def native_to_reference(parameters, handedness, center):
    pixel, spacing, yaw, *offset = parameters
    matrix = np.eye(4)
    matrix[:3, :3] = rotation(yaw, handedness) @ np.array(
        ((0, 0, pixel), (0, -pixel, 0), (spacing, 0, 0)),
    )
    matrix[:3, 3] = offset - matrix[:3, :3] @ center
    return matrix


def point_similarity(tree, points, sigma):
    distances, _ = tree.query(points, distance_upper_bound=3.5 * sigma)
    return np.exp(-0.5 * (distances / sigma) ** 2)


def fit_reference(native, reference, *, iterations=20, native_grid=None):
    """Fit scale, translation and axial rotation for both native x handednesses."""
    fit_points, fit_codes = reference.sampled_points, reference.sampled_codes
    atlas_tree = cKDTree(fit_points)
    atlas_grid = DistanceGrid.from_points(fit_points, (1.4, 1.4, 1.4), (10, 10, 10), [(1, 1, 1)])
    if native_grid is None:
        native_grid = native_distance_grid(native)
    # Use a thinner set during optimization and rescore each candidate with all cells.
    search_samples = []
    for code in np.unique(fit_codes):
        indices = np.flatnonzero(fit_codes == code)
        search_samples.append(indices[min(1, len(indices) - 1)::3])
    search_indices = np.sort(np.concatenate(search_samples))
    search_points, search_codes = fit_points[search_indices], fit_codes[search_indices]
    ref_z, search_z = fit_points[:, 2], search_points[:, 2]
    xy_mid = (np.percentile(fit_points[:, :2], 5, axis=0) + np.percentile(fit_points[:, :2], 95, axis=0)) / 2
    pixel_bounds = np.asarray((150, 280)) / max(native.shape[1:])
    nominal_pixel = np.sqrt(np.prod(pixel_bounds))
    nominal_spacing = np.sqrt(np.prod(SLICE_BOUNDS))
    depth_min, depth_max = np.percentile(ref_z, (0.5, 99.5))
    depth_edges = np.linspace(depth_min, depth_max, max(3, int(np.ceil((depth_max - depth_min) / 38)) + 1))
    common = [tuple(pixel_bounds), SLICE_BOUNDS, (-YAW_LIMIT, YAW_LIMIT),
              (xy_mid[0] - 45, xy_mid[0] + 45), (xy_mid[1] - 55, xy_mid[1] + 55)]
    half_shape_xyz = np.asarray(native.shape[::-1]) / 2
    hypotheses = []

    def score(parameters, handedness, *, exact=False, validate=False):
        pixel, spacing, yaw = parameters[:3]
        offset = parameters[3:]
        widths = np.array((pixel, pixel, spacing))
        orient = rotation(yaw, handedness)
        query, weights = native.held_out_xyz, native.held_out_weights
        if not validate:
            query, weights = native.training_xyz, native.training_weights
        query = (query * widths) @ orient.T + offset
        if exact:
            forward_similarity = point_similarity(atlas_tree, query, FORWARD_SIGMA_MM)
        else:
            forward_similarity = np.exp(-0.5 * (atlas_grid.sample(query) / FORWARD_SIGMA_MM) ** 2)
        forward = np.average(forward_similarity, weights=weights)

        # The inverse uses a rotation/reflection without dividing by voxel size.
        # Both sets of reverse coordinates therefore remain in metric units.
        half_fov = half_shape_xyz * widths
        points, codes_in_depth, depths = (fit_points, fit_codes, ref_z) if exact else (search_points, search_codes, search_z)
        lo, hi = np.searchsorted(depths, (offset[2] - half_fov[2], offset[2] + half_fov[2]))
        atlas_local = (points[lo:hi] - offset) @ orient
        boundary = half_fov - np.abs(atlas_local)
        nearest_edge = np.minimum(np.minimum(boundary[:, 0], boundary[:, 1]), boundary[:, 2])
        inside = nearest_edge > 0
        codes = codes_in_depth[lo:hi][inside]
        atlas_local = atlas_local[inside]
        reverse = 0.0
        matched_codes = []
        support_span = 0.0
        if len(codes):
            # Fade reverse samples across the crop edge for a stable objective.
            edge = np.clip(nearest_edge[inside] / 2.0, 0, 1)
            if exact:
                tree = cKDTree(native.training_xyz * widths)
                similarity = point_similarity(tree, atlas_local, REVERSE_SIGMA_MM)
            else:
                ratio = np.interp(spacing / pixel, REVERSE_RATIOS, np.arange(len(REVERSE_RATIOS)))
                first = int(ratio)
                distance = native_grid.sample(atlas_local / widths, first, ratio - first) * pixel
                similarity = np.exp(-0.5 * (distance / REVERSE_SIGMA_MM) ** 2)
            counts = np.bincount(codes, weights=edge, minlength=43)
            totals = np.bincount(codes, weights=edge * similarity, minlength=43)
            valid = counts > 0
            # Each class has weight sqrt(visible samples) rather than voxel count.
            class_weights = np.sqrt(counts[valid])
            reverse = np.sum(totals[valid] / class_weights) / class_weights.sum()
            support_span = np.ptp(atlas_local[:, 2])
            required_span = min(22.0, 0.65 * native.shape[0] * spacing)
            expected_samples = 30 if exact else 10
            reverse *= min(1.0, edge.sum() / expected_samples) * min(1.0, support_span / required_span)
            if validate:
                matched_codes = np.unique(codes[similarity >= np.exp(-0.5)]).tolist()

        prior = 0.10 * np.log(pixel / nominal_pixel) ** 2 + 0.022 * np.log(spacing / nominal_spacing) ** 2
        prior += 0.012 * ((yaw / YAW_LIMIT) ** 2 + np.sum(((offset[:2] - xy_mid) / (45, 55)) ** 2))
        combined = forward ** 0.4 * reverse ** 0.6 - prior
        return combined, forward, reverse, prior, len(codes), support_span, matched_codes

    def loss(parameters, handedness):
        return -score(parameters, handedness)[0]

    for handedness in (-1, 1):
        for lower, upper in zip(depth_edges[:-1], depth_edges[1:], strict=True):
            bounds = [*common, (lower, upper)]
            args = (handedness,)
            result = optimize.differential_evolution(loss, bounds, args=args, maxiter=iterations,
                                                      popsize=5, polish=False, rng=167, tol=0.01)
            # Depth bands seed the search. Allow refinement across each band edge.
            local_lower = np.maximum(np.array(bounds)[:, 0], result.x - (0.05, 0.22, 0.13, 12, 12, 9))
            local_upper = np.minimum(np.array(bounds)[:, 1], result.x + (0.05, 0.22, 0.13, 12, 12, 9))
            local_lower[-1] = max(depth_min, result.x[-1] - 9)
            local_upper[-1] = min(depth_max, result.x[-1] + 9)
            polished = optimize.minimize(loss, result.x, args=args, method="Powell",
                                         bounds=list(zip(local_lower, local_upper, strict=True)),
                                         options={"maxfev": 105, "xtol": 0.004, "ftol": 0.001})
            parameters = polished.x if polished.fun < result.fun else result.x
            training_score, training_forward, *_ = score(parameters, *args, exact=True)
            evaluation, forward, reverse, prior, count, span, matched_codes = score(
                parameters, *args, exact=True, validate=True)
            names = ("pixel_spacing", "slice_spacing", "yaw", "center_x", "center_y", "center_z")
            search_bounds = np.asarray([*common, (depth_min, depth_max)])
            position = (parameters - search_bounds[:, 0]) / np.ptp(search_bounds, axis=1)
            hypotheses.append({
                "handedness": handedness, "slice_direction": 1,
                "native_zyx_to_ras_xyz": native_to_reference(parameters, *args, native.center),
                "pixel_mm": parameters[0], "slice_mm": parameters[1], "yaw_deg": np.rad2deg(parameters[2]),
                "center_ras_mm": parameters[3:], "training_forward": training_forward,
                "held_out_forward": forward, "training_reverse": reverse, "regularization": prior,
                "training_score": training_score, "score": evaluation, "reverse_points_in_fov": count,
                "reverse_axial_span_mm": span, "matched_reference_codes": matched_codes,
                "bounds_reached": [name for name, value in zip(names, position, strict=True)
                                   if value <= 0.04 or value >= 0.96],
            })
    return sorted(hypotheses, key=lambda item: item["score"], reverse=True)
