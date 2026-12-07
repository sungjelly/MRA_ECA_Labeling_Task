"""Measure width on Hessian-guided planes along 3D vessel centerlines."""

import numpy as np
from scipy import ndimage

from scripts.segmentation.vessel_centerlines import trace_centerlines


PLANE_RESOLUTION = 0.35
MAX_PLANE_RADIUS = 14.0
PROFILE_STEP = 1.0
JUMP_WIDTH_RATIO = 1.35
JUMP_ABSOLUTE_WIDTH = 0.75
JUMP_WINDOW = 3.0
MIN_AXIS_CONFIDENCE = 0.15
MIN_AXIS_AGREEMENT = 0.75


def interpolate_path(points, arc, samples):
    return np.column_stack([np.interp(samples, arc, coordinate) for coordinate in points.T])


def resample_branch(points, field, closed):
    """Smooth voxel stair steps and sample the centerline at near-uniform arc length."""
    mode = "wrap" if closed else "nearest"
    base = points[:-1] if closed else points
    smooth = ndimage.gaussian_filter1d(base.astype(np.float64), 0.8, axis=0, mode=mode)
    if closed:
        smooth = np.vstack((smooth, smooth[0]))
    else:
        smooth[[0, -1]] = points[[0, -1]]
    outside = ndimage.map_coordinates(field, smooth.T, order=1, prefilter=False) <= 0
    smooth[outside] = points[outside]

    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(smooth, axis=0), axis=1))]
    length = float(arc[-1])
    if length <= 0:
        return None
    distances = np.linspace(0.0, length, int(np.ceil(length / PROFILE_STEP)) + 1)
    if closed:
        distances = distances[:-1]
        left, right = (distances - 1.5) % length, (distances + 1.5) % length
    else:
        left, right = distances - 1.5, distances + 1.5
    centers = interpolate_path(smooth, arc, distances)
    tangent = interpolate_path(smooth, arc, right) - interpolate_path(smooth, arc, left)
    norm = np.linalg.norm(tangent, axis=1, keepdims=True)
    tangent = np.divide(tangent, norm, out=np.zeros_like(tangent), where=norm > 0)
    after = np.searchsorted(arc, distances).clip(1, len(arc) - 1)
    closest = np.where(arc[after] - distances < distances - arc[after - 1], after, after - 1)
    return length, distances, centers, tangent, points[closest]


def plane_width(field, center, normal, estimated_radius):
    """Return area-equivalent diameter and minor-to-major aspect of one mask section."""
    if np.dot(normal, normal) < 0.5:
        return np.nan, np.nan
    basis = np.eye(3)[np.argmin(np.abs(normal))]
    u = np.cross(normal, basis)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    radius = min(MAX_PLANE_RADIUS, max(3.0, 2 * estimated_radius + 1.0))
    for half_width in dict.fromkeys((radius, MAX_PLANE_RADIUS)):
        half = int(np.ceil(half_width / PLANE_RESOLUTION))
        grid = np.arange(-half, half + 1) * PLANE_RESOLUTION
        a, b = np.meshgrid(grid, grid, indexing="ij")
        plane = center[:, None, None] + u[:, None, None] * a + v[:, None, None] * b
        signed = ndimage.map_coordinates(field, plane, order=1, mode="constant", cval=-1.0, prefilter=False)
        islands, _ = ndimage.label(signed >= 0, structure=np.ones((3, 3), dtype=bool))
        middle = islands[half, half]
        if middle == 0:
            return np.nan, np.nan
        section = islands == middle
        if np.any(section[[0, -1], :]) or np.any(section[:, [0, -1]]):
            continue
        area = int(np.count_nonzero(section)) * PLANE_RESOLUTION**2
        diameter = 2 * np.sqrt(area / np.pi)
        positions = np.column_stack((a[section], b[section]))
        centered = positions - positions.mean(axis=0)
        covariance = centered.T @ centered / len(centered) + np.eye(2) * PLANE_RESOLUTION**2 / 12
        radii = np.linalg.eigvalsh(covariance)
        return float(diameter), float(np.sqrt(radii[0] / radii[1]))
    return np.nan, np.nan


def width_jumps(distances, widths, eligible, *, loop_length=None):
    """Compare local medians on either side of a station along one branch."""
    contrasts = np.full(len(distances), np.nan)
    jumps = np.zeros(len(distances), dtype=bool)
    valid = eligible & np.isfinite(widths)
    for i in np.flatnonzero(valid):
        distance = distances - distances[i]
        if loop_length is not None:
            distance = (distance + loop_length / 2) % loop_length - loop_length / 2
        left = widths[valid & (distance <= -0.5) & (distance >= -JUMP_WINDOW - 1e-8)]
        right = widths[valid & (distance >= 0.5) & (distance <= JUMP_WINDOW + 1e-8)]
        if min(len(left), len(right)) < 2:
            continue
        small, large = sorted((float(np.median(left)), float(np.median(right))))
        contrasts[i] = large / small
        jumps[i] = contrasts[i] >= JUMP_WIDTH_RATIO and large - small >= JUMP_ABSOLUTE_WIDTH
    return contrasts, jumps


def measure_width_profiles(mask, origin, axis_lookup, subcomponents):
    """Trace each branch and preserve measured widths, flags, and exact sample locations."""
    inside = ndimage.distance_transform_edt(mask).astype(np.float32)
    field = inside - ndimage.distance_transform_edt(~mask).astype(np.float32)
    profiles = []
    lengths = []
    for branch_id, branch in enumerate(trace_centerlines(mask), start=1):
        path = resample_branch(branch["points"], field, branch["closed"])
        if path is None:
            continue
        length, distances, centers, tangent, nodes = path
        lengths.append(length)
        axes, confidence = axis_lookup(nodes + origin)
        dots = np.einsum("ij,ij->i", tangent, axes)
        use_axis = (confidence >= MIN_AXIS_CONFIDENCE) & (np.abs(dots) >= MIN_AXIS_AGREEMENT)
        tangent[use_axis] = (0.65 * tangent[use_axis] + 0.35 * axes[use_axis] * np.sign(dots[use_axis, None]))
        normal_length = np.linalg.norm(tangent, axis=1, keepdims=True)
        normals = np.divide(tangent, normal_length, out=np.zeros_like(tangent), where=normal_length > 0)
        widths, aspects = np.array([plane_width(field, center, normal, radius) for center, normal, radius in
                                   zip(centers, normals, inside[tuple(nodes.T)], strict=True)]).T

        measured = np.isfinite(widths)
        branch_width = float(np.median(widths[measured])) if measured.any() else 0.0
        junction_trim = max(2.0, min(6.0, 0.75 * branch_width))
        trim_start = junction_trim if branch["start_junction"] else 1.5
        trim_end = junction_trim if branch["end_junction"] else 1.5
        interior = (distances >= trim_start) & (length - distances >= trim_end)
        if branch["closed"]:
            interior[:] = True
        ratios, jumps = width_jumps(distances, widths, interior, loop_length=length if branch["closed"] else None)
        section_ids = subcomponents[tuple((nodes + origin).T)]
        profiles.append({"branch": branch_id, "length": length, "distances": distances, "centers": centers + origin,
                         "widths": widths, "aspects": aspects, "interior": interior, "use_axis": use_axis,
                         "ratios": ratios, "jumps": jumps, "subcomponents": section_ids})
    return profiles, lengths
