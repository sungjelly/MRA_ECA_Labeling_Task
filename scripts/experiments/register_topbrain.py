"""Align native ICA and VA tracks to TopBrain v1 MRA annotation coordinates."""

from dataclasses import dataclass

import nibabel as nib
import numpy as np
from scipy import ndimage, optimize


@dataclass(frozen=True)
class AxialTrack:
    z: np.ndarray
    xy: np.ndarray

    def sample(self, z):
        xy = np.column_stack([np.interp(z, self.z, axis) for axis in self.xy.T])
        upper = np.searchsorted(self.z, z)
        previous = self.z[np.clip(upper - 1, 0, len(self.z) - 1)]
        following = self.z[np.clip(upper, 0, len(self.z) - 1)]
        nearest = np.minimum(np.abs(z - previous), np.abs(z - following))
        # Charge extrapolation and sizeable gaps, while allowing interpolation between slices.
        z_error = np.maximum.reduce((self.z[0] - z, z - self.z[-1], nearest - 1.25))
        return xy, np.maximum(z_error, 0), nearest


def target_anchors(groups, ica_ids, va_ids, *, first_slice=0):
    """Return reviewed cross-section centers inside the selected upper slab."""
    if groups.ndim != 3 or len(ica_ids) != 2 or len(va_ids) != 2:
        raise ValueError("Expected a 3D vessel group map and two group IDs for each anchor family.")
    if len(set((*ica_ids, *va_ids))) != 4 or min(*ica_ids, *va_ids) <= 0:
        raise ValueError("Anchor group IDs must be distinct positive integers.")
    if not 0 <= first_slice < groups.shape[0]:
        raise ValueError("The first anchor slice is outside the native volume.")
    tracks = []
    for family in (ica_ids, va_ids):
        identified = []
        for group in family:
            zyx = np.argwhere(groups[first_slice:] == group).astype(float)
            zyx[:, 0] += first_slice
            slices, starts, counts = np.unique(zyx[:, 0], return_index=True, return_counts=True)
            usable = counts >= 3
            if np.count_nonzero(usable) < 6:
                raise ValueError(f"Anchor group {group} requires usable cross-sections on at least six slices.")
            centers = np.add.reduceat(zyx[:, 1:], starts, axis=0) / counts[:, None]
            identified.append(np.column_stack((slices[usable], centers[usable])))
        tracks.extend(sorted(identified, key=lambda centers: np.median(centers[:, 2])))
    return tuple(tracks)


def reference_tracks(image, labels):
    """Measure per-level RAS centers if the four reference vessels are present."""
    if labels.ndim != 3 or labels.shape != image.shape:
        raise ValueError("TopBrain annotation shape must match its three-dimensional image grid.")
    if labels.dtype.kind not in "iu" or not np.isfinite(image.affine).all():
        raise ValueError("Expected integer TopBrain segmentation labels with a finite affine.")
    spacing = nib.affines.voxel_sizes(image.affine)
    if np.any(spacing <= 0) or np.linalg.matrix_rank(image.affine[:3, :3]) < 3:
        raise ValueError("TopBrain annotation has an invalid spatial affine.")
    bin_size = float(np.clip(np.min(spacing), 0.5, 1.0))
    boxes = ndimage.find_objects(labels, max_label=24)
    tracks = {}
    for code in (4, 6, 23, 24):
        box = boxes[code - 1]
        if box is None:
            return None
        lower = np.asarray([part.start for part in box])
        points = np.argwhere(labels[box] == code) + lower
        ras = nib.affines.apply_affine(image.affine, points)
        bins = np.rint(ras[:, 2] / bin_size).astype(np.int32)
        _, index, counts = np.unique(bins, return_inverse=True, return_counts=True)
        centers = np.column_stack([
            np.bincount(index, weights=coordinate) / counts for coordinate in ras.T
        ])
        if len(centers) < 6 or np.ptp(centers[:, 2]) < 5:
            return None
        tracks[code] = AxialTrack(centers[:, 2], centers[:, :2])
    return tracks


def native_to_ras(parameters, handedness, center):
    """Build the native z,y,x to RAS x,y,z affine for a fitted axial pose."""
    pixel, slice_spacing, yaw, x, y, z = parameters
    cosine, sine = np.cos(yaw) * pixel, np.sin(yaw) * pixel
    matrix = np.array([
        [0, sine, handedness * cosine, x],
        [0, -cosine, handedness * sine, y],
        [slice_spacing, 0, 0, z],
        [0, 0, 0, 1],
    ])
    matrix[:3, 3] -= matrix[:3, :3] @ center
    return matrix


def fit_subject(image, labels, anchors, pixel_bounds=(0.195, 0.365), slice_bounds=(0.45, 1.60)):
    """Fit both handednesses to four reviewed tracks and score held-out cross-sections."""
    reference = reference_tracks(image, labels)
    if reference is None:
        return None
    center = np.median(np.vstack(anchors), axis=0)
    training = tuple(track[np.arange(len(track)) % 3 != 1] - center for track in anchors)
    validation = tuple(track[np.arange(len(track)) % 3 == 1] - center for track in anchors)
    track_indices = np.repeat(np.arange(4), [len(track) for track in training])
    weights = np.concatenate([np.full(len(track), 1 / (4 * len(track))) for track in training])
    training_points = np.vstack(training)
    yaw_limit = np.deg2rad(25)
    nominal_pixel = np.sqrt(np.prod(pixel_bounds))
    nominal_slice = np.sqrt(np.prod(slice_bounds))
    possible = []

    # RAS x increases toward patient right. Negative handedness maps native low x to R.
    for handedness, codes in ((-1, (4, 6, 23, 24)), (1, (6, 4, 24, 23))):
        tracks = tuple(reference[code] for code in codes)
        z_min = max(track.z[0] for track in tracks)
        z_max = min(track.z[-1] for track in tracks)
        if z_max - z_min < 5:
            continue
        native_xy = handedness * training_points[:, 2] - 1j * training_points[:, 1]
        native_mean = np.dot(weights, native_xy)
        centered = native_xy - native_mean
        variance = np.dot(weights, np.abs(centered) ** 2)
        if variance <= 0:
            raise ValueError("Target anchor tracks must span multiple in-plane positions.")

        def sampled(z):
            matches = [track.sample(z[track_indices == index]) for index, track in enumerate(tracks)]
            return np.vstack([item[0] for item in matches]), np.concatenate([item[1] for item in matches])

        def crop_pose(slice_spacing, depth):
            xy, dz = sampled(training_points[:, 0] * slice_spacing + depth)
            ref_xy = xy[:, 0] + 1j * xy[:, 1]
            ref_mean = np.dot(weights, ref_xy)
            cross = np.dot(weights, np.conjugate(centered) * (ref_xy - ref_mean))
            yaw = np.clip(np.angle(cross), -yaw_limit, yaw_limit)
            rotation = np.exp(1j * yaw)
            pixel = np.clip((cross / rotation).real / variance, *pixel_bounds)
            translation = ref_mean - pixel * rotation * native_mean
            errors = np.hypot(np.abs(pixel * rotation * native_xy + translation - ref_xy), dz)
            # Limit the influence of a single anomalous reference cross-section.
            score = np.dot(weights, np.sqrt(1 + np.square(errors / 4)) - 1)
            return score, np.array((pixel, slice_spacing, yaw, translation.real, translation.imag, depth))

        def residuals(parameters):
            pixel, slice_spacing, yaw, x, y, z = parameters
            xy, dz = sampled(training_points[:, 0] * slice_spacing + z)
            transformed = pixel * np.exp(1j * yaw) * native_xy + (x + 1j * y)
            distance = np.hypot(np.abs(transformed - xy[:, 0] - 1j * xy[:, 1]), dz)
            robust = np.sqrt(2 * (np.sqrt(1 + np.square(distance / 4)) - 1))
            return np.r_[robust * np.sqrt(weights), 0.12 * np.log(pixel / nominal_pixel),
                         0.12 * np.log(slice_spacing / nominal_slice)]

        z_grid = np.arange(z_min, z_max + 0.5, 1.5).clip(z_min, z_max)
        candidates = sorted(
            (crop_pose(spacing, z) for spacing in np.linspace(*slice_bounds, 7) for z in z_grid),
            key=lambda candidate: candidate[0],
        )
        seeds = []
        for _, parameters in candidates:
            if all(abs(parameters[-1] - old[-1]) > 4 or abs(parameters[1] - old[1]) > 0.18 for old in seeds):
                seeds.append(parameters)
            if len(seeds) == 3:
                break
        bounds = (
            [pixel_bounds[0], slice_bounds[0], -yaw_limit, -np.inf, -np.inf, z_min],
            [pixel_bounds[1], slice_bounds[1], yaw_limit, np.inf, np.inf, z_max],
        )
        for seed in seeds:
            fit = optimize.least_squares(residuals, seed, bounds=bounds, max_nfev=100)
            pixel, slice_spacing, angle, x, y, z = fit.x
            errors, coverage, in_plane_errors, axial_errors = [], [], [], []
            for track, observed in zip(tracks, validation, strict=True):
                ref_xy, dz, nearest = track.sample(observed[:, 0] * slice_spacing + z)
                native = handedness * observed[:, 2] - 1j * observed[:, 1]
                projected = pixel * np.exp(1j * angle) * native + (x + 1j * y)
                dxy = np.abs(projected - ref_xy[:, 0] - 1j * ref_xy[:, 1])
                distances = np.hypot(dxy, dz)
                errors.append(float(np.mean(distances)))
                coverage.append(float(np.mean(nearest <= 2.0)))
                in_plane_errors.append(float(np.mean(dxy)))
                axial_errors.append(float(np.mean(dz)))

            mean_error = float(np.mean(errors))
            mean_coverage = float(np.mean(coverage))
            common_native_z = (np.asarray([z_min, z_max]) - z) / slice_spacing + center[0]
            native_anchor_z = [max(track[0, 0] for track in anchors), min(track[-1, 0] for track in anchors)]
            supported_z = [max(common_native_z[0], native_anchor_z[0]), min(common_native_z[1], native_anchor_z[1])]
            score = mean_coverage * np.exp(-(mean_error + 0.25 * max(errors)) / 6)
            limits = []
            for name, value, (low, high) in zip(
                ("pixel_spacing", "slice_spacing"), fit.x[:2], (pixel_bounds, slice_bounds), strict=True,
            ):
                if min(value - low, high - value) < 0.02 * (high - low):
                    limits.append(name)
            possible.append({
                "native_zyx_to_ras_xyz": native_to_ras(fit.x, handedness, center),
                "score": float(score),
                "held_out_mean_mm": mean_error,
                "held_out_track_mm": errors,
                "held_out_in_plane_mm": float(np.mean(in_plane_errors)),
                "held_out_axial_error_mm": float(np.mean(axial_errors)),
                "held_out_coverage": mean_coverage,
                "held_out_track_coverage": coverage,
                "reference_anchor_codes": list(codes),
                "pixel_mm": float(pixel),
                "slice_mm": float(slice_spacing),
                "in_plane_rotation_radians": float(angle),
                "track_center_ras_z_mm": float(z),
                "native_covered_slice_range": [float(value) for value in supported_z],
                "handedness": handedness,
                "bounds_reached": limits,
            })
    if not possible:
        return None
    return max(possible, key=lambda result: result["score"])
