"""Fit cropped axial vessel geometry to an atlas without vessel correspondences."""

from dataclasses import dataclass

import nibabel as nib
import numpy as np
from scipy import ndimage, optimize
from scipy.spatial import cKDTree


@dataclass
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


def transform_matrix(parameters, handedness, shape):
    """Map native array coordinates (slice, y, x) to MNI world (x, y, z)."""
    pixel, spacing, angle, x, y, top = parameters
    cosine, sine = np.cos(angle), np.sin(angle)
    matrix = np.array([[0, pixel * sine, handedness * pixel * cosine, x],
                       [0, -pixel * cosine, handedness * pixel * sine, y],
                       [spacing, 0, 0, top], [0, 0, 0, 1]])
    center = np.array([shape[0] - 1, (shape[1] - 1) / 2, (shape[2] - 1) / 2])
    matrix[:3, 3] -= matrix[:3, :3] @ center
    return matrix


def atlas_union(image, stride=3):
    """Pool all atlas channels into an identity-free registration target."""
    shape = tuple((size - 1) // stride + 1 for size in image.shape[:3])
    union = np.zeros(shape, dtype=np.float32)
    for channel in range(image.shape[-1]):
        values = np.asarray(image.dataobj[::stride, ::stride, ::stride, channel], dtype=np.float32)
        if not np.all(np.isfinite(values)) or not np.any(values > 0):
            raise ValueError(f"Atlas channel {channel} has invalid probability data.")
        np.maximum(union, np.clip(values, 0, 1), out=union)
    affine = image.affine @ np.diag([stride, stride, stride, 1])
    spacing = nib.affines.voxel_sizes(affine)
    support = union >= 0.07
    distance = ndimage.distance_transform_edt(~support, sampling=spacing).astype(np.float32)
    blurred = ndimage.gaussian_filter(union, 2.0 / spacing)
    # Take one high-support point per coarse cell to balance long and thick vessels.
    candidates = np.argwhere(support)
    weights = union[tuple(candidates.T)]
    order = np.argsort(-weights, kind="stable")
    _, chosen = np.unique(candidates[order] // 3, axis=0, return_index=True)
    chosen = order[chosen]
    return (np.linalg.inv(affine), distance, blurred,
            nib.affines.apply_affine(affine, candidates[chosen]), weights[chosen])


def fit_geometry(mask, atlas, pixel_bounds, spacing_bounds, superior_bounds, handednesses):
    """Fit distinct depth/handedness hypotheses and evaluate held-out native slices."""
    inverse_atlas, distance, blurred, atlas_points, atlas_weights = atlas
    # The default bounds encode a broad axial MRA field of view. Their geometric
    # midpoints only set the distance metric and a weak scale regularizer.
    pixel_size = np.sqrt(np.prod(pixel_bounds))
    slice_spacing = np.sqrt(np.prod(spacing_bounds))
    native_scale = np.array([slice_spacing, pixel_size, pixel_size])
    training, held_out = vessel_features(mask)
    training_tree = cKDTree(training.points * native_scale)
    shape = np.asarray(mask.shape)

    def geometry_score(parameters, handedness, features):
        matrix = transform_matrix(parameters, handedness, shape)
        mni = nib.affines.apply_affine(matrix, features.points)
        ijk = nib.affines.apply_affine(inverse_atlas, mni)
        d = ndimage.map_coordinates(distance, ijk.T, order=1, mode="constant", cval=50, prefilter=False)
        p = ndimage.map_coordinates(blurred, ijk.T, order=1, mode="constant", cval=0, prefilter=False)
        forward = np.average(0.70 * np.exp(-0.5 * (d / 3.0) ** 2) + 0.30 * p,
                             weights=features.weights)

        top = parameters[-1]
        bottom = top - (shape[0] - 1) * parameters[1]
        z = atlas_points[:, 2]
        in_slabs = (z >= bottom) & (z <= top)
        # Match only atlas points inside the observed slab and image footprint.
        # Reverse evaluation uses the training tree in both folds so held-out
        # queries are not penalized for their reduced through-plane sampling.
        native = nib.affines.apply_affine(np.linalg.inv(matrix), atlas_points[in_slabs])
        inside = np.all((native[:, 1:] >= 0) & (native[:, 1:] < shape[1:] - 1), axis=1)
        native = native[inside]
        reverse = 0.0
        if len(native):
            d, _ = training_tree.query(native * native_scale)
            reverse = np.average(np.exp(-0.5 * (d / 4.0) ** 2), weights=atlas_weights[in_slabs][inside])
            # Prevent empty or grazing overlaps from winning on a few points.
            reverse *= min(1.0, len(native) / 10)
        return float(forward), float(reverse), len(native)

    def objective(parameters, handedness):
        forward, reverse, _ = geometry_score(parameters, handedness, training)
        pixel, spacing, rotation, x, y, _ = parameters
        prior = 0.10 * np.log(pixel / pixel_size) ** 2 + 0.022 * np.log(spacing / slice_spacing) ** 2
        prior += 0.012 * ((rotation / 0.4) ** 2 + (x / 50) ** 2 + (y / 55) ** 2)
        # Strong coverage in one direction cannot compensate for a grazing
        # match in the other, such as a few atlas points crossing a busy crop.
        # Give reverse coverage more weight because some segmented native
        # vessels are outside the atlas's label set.
        return -(forward ** 0.4 * reverse ** 0.6) + prior

    common = [pixel_bounds, spacing_bounds, (-0.40, 0.40), (-45.0, 45.0), (-65.0, 45.0)]
    depth_edges = np.linspace(*superior_bounds, max(2, int(np.ceil(np.ptp(superior_bounds) / 28)) + 1))
    hypotheses = []
    for handedness in handednesses:
        for lo, hi in zip(depth_edges[:-1], depth_edges[1:], strict=True):
            bounds = [*common, (lo, hi)]
            result = optimize.differential_evolution(objective, bounds, args=(handedness,),
                                                     rng=167, maxiter=58, popsize=7, polish=False)
            parameters = result.x
            forward, reverse, atlas_count = geometry_score(parameters, handedness, training)
            check_forward, _, _ = geometry_score(parameters, handedness, held_out)
            # Only the forward term uses held-out native slices.
            evaluation = -float(result.fun) + (check_forward ** 0.4 - forward ** 0.4) * reverse ** 0.6
            relative = (parameters - np.asarray(bounds)[:, 0]) / np.ptp(bounds, axis=1)
            names = ("pixel_spacing", "slice_spacing", "axial_rotation", "center_x", "center_y")
            limits = [name for name, value in zip(names, relative[:5], strict=True)
                      if value < 0.04 or value > 0.96]
            if abs(parameters[-1] - superior_bounds[0]) < 1 or abs(parameters[-1] - superior_bounds[1]) < 1:
                limits.append("superior_depth")
            hypotheses.append({
                "handedness": handedness, "native_zyx_to_mni_xyz": transform_matrix(parameters, handedness, shape),
                "pixel_mm": float(parameters[0]), "slice_mm": float(parameters[1]),
                "axial_rotation_rad": float(parameters[2]), "superior_mni_z_mm": float(parameters[5]),
                "training_forward": forward, "held_out_forward": check_forward,
                "reverse": reverse, "atlas_points_inside_scan": atlas_count,
                "bounds_reached": limits, "score": evaluation,
            })
    return sorted(hypotheses, key=lambda pose: pose["score"], reverse=True)


def sample_channels(image, points, transforms):
    """Interpolate every release channel without materializing the 4D atlas."""
    inverse = np.linalg.inv(image.affine)
    voxels = [nib.affines.apply_affine(inverse @ transform, points) for transform in transforms]
    lower = np.maximum(0, np.floor(np.min([coords.min(axis=0) for coords in voxels], axis=0)).astype(int))
    upper = np.minimum(image.shape[:3], np.ceil(np.max([coords.max(axis=0) for coords in voxels], axis=0)).astype(int) + 1)
    matrices = [np.zeros((len(points), image.shape[-1]), dtype=np.float32) for _ in transforms]
    if np.any(lower >= upper):
        return matrices
    crop = tuple(slice(lo, hi) for lo, hi in zip(lower, upper, strict=True))
    relative = [(coords - lower).T for coords in voxels]
    for channel in range(image.shape[-1]):
        values = np.asarray(image.dataobj[(*crop, channel)], dtype=np.float32)
        for matrix, coords in zip(matrices, relative, strict=True):
            matrix[:, channel] = ndimage.map_coordinates(values, coords, order=1, mode="constant", cval=0,
                                                          prefilter=False)
        del values
    for matrix in matrices:
        np.clip(matrix, 0, 1, out=matrix)
    return matrices
