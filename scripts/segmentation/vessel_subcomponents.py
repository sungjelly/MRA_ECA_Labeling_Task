"""Build local vessel subcomponents from aligned multiscale Hessian axes."""

from itertools import product

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from scripts.segmentation.hessian_vesselness import (
    sampled_hessian, smoothed_hessian_input, tube_response_from_ordered_eigenvalues,
)


AXIS_AGREEMENT = np.cos(np.deg2rad(40))
STEP_AGREEMENT = np.cos(np.deg2rad(53))
MIN_CONFIDENCE = 0.15
MIN_SECTION_VOXELS = 12
WALL_STEPS = 4
HALF_NEIGHBORS = tuple(d for d in product((-1, 0, 1), repeat=3) if d > (0, 0, 0))


def winning_axes(raw, coords, landmarks, scales, curvature_scale):
    """Compute unsigned axes in voxel index coordinates at the highest-scoring scale."""
    intensity = (raw.astype(np.float32) - landmarks.tissue) / landmarks.bright_span
    strength = curvature_scale / landmarks.bright_span
    axes = np.zeros(coords.shape, dtype=np.float32)
    confidence = np.zeros(len(coords), dtype=np.float32)
    best_scores = np.zeros_like(confidence)
    scale_index = np.full(len(coords), -1, dtype=np.int8)
    rows = np.arange(len(coords))
    for index, scale in enumerate(scales):
        print(f"  Hessian axes at scale {tuple(scale)}", flush=True)
        padded = smoothed_hessian_input(intensity, scale, mode="nearest")
        values, basis = np.linalg.eigh(sampled_hessian(padded, tuple(coords.T), scale))
        del padded
        order = np.argsort(np.abs(values), axis=-1)
        values = np.take_along_axis(values, order, axis=-1)
        shape, magnitude = tube_response_from_ordered_eigenvalues(values)
        response = shape * -np.expm1(-2 * (magnitude / strength)**2)
        improved = response > best_scores
        chosen = rows[improved]
        native_axis = basis[chosen, :, order[chosen, 0]] * np.asarray(scale, dtype=np.float32)
        axes[improved] = native_axis / np.linalg.norm(native_axis, axis=1, keepdims=True)
        absolute = np.abs(values[improved])
        confidence[improved] = (absolute[:, 1] - absolute[:, 0]) / absolute[:, 2]
        best_scores[improved] = response[improved]
        scale_index[improved] = index
    return axes, confidence, best_scores, scale_index


def neighbor_edges(coords, shape):
    """Yield edges between the sparse, lexicographically ordered growth voxels."""
    if not len(coords):
        return
    flat = np.ravel_multi_index(coords.T, shape)
    strides = np.array([shape[1] * shape[2], shape[2], 1], dtype=np.int64)
    for offset in HALF_NEIGHBORS:
        valid = np.all((coords + offset >= 0) & (coords + offset < shape), axis=1)
        starts = np.flatnonzero(valid)
        keys = flat[starts] + np.dot(strides, offset)
        ends = np.searchsorted(flat, keys)
        found = (ends < len(flat)) & (flat[np.minimum(ends, len(flat) - 1)] == keys)
        yield starts[found], ends[found], np.asarray(offset, dtype=np.float32)


def directed_sections(coords, axes, confidence, seeds, shape, *, wall_steps=WALL_STEPS):
    """Form provisional sections, and identify tips having oriented edges in one direction."""
    count = len(coords)
    if not count:
        return np.empty(0, np.int32), np.empty(0, np.int32), np.empty((0, 3), np.float32)

    all_sources, all_targets, links_a, links_b = [], [], [], []
    forward = np.zeros(count, dtype=bool)
    backward = np.zeros_like(forward)
    reliable = confidence >= MIN_CONFIDENCE
    for source, target, step in neighbor_edges(coords, shape):
        all_sources.append(source)
        all_targets.append(target)
        direction = step / np.linalg.norm(step)
        first, second = axes[source], axes[target]
        a, b = first @ direction, second @ direction
        same = np.abs(np.einsum("ij,ij->i", first, second))
        allowed = (reliable[source] & reliable[target] & (same >= AXIS_AGREEMENT)
                   & (np.abs(a) >= STEP_AGREEMENT) & (np.abs(b) >= STEP_AGREEMENT))
        source, target, a, b = source[allowed], target[allowed], a[allowed], b[allowed]
        links_a.append(source)
        links_b.append(target)
        forward[source[a > 0]] = True
        backward[source[a < 0]] = True
        forward[target[b < 0]] = True
        backward[target[b > 0]] = True

    row, column = np.concatenate(links_a), np.concatenate(links_b)
    graph = csr_matrix((np.ones(row.size, dtype=bool), (row, column)), shape=(count, count))
    n_sections, codes = connected_components(graph, directed=False)
    sizes = np.bincount(codes, minlength=n_sections)
    seed_counts = np.bincount(codes[seeds], minlength=n_sections)
    large = (sizes >= MIN_SECTION_VOXELS) | ((seed_counts > 0) & (sizes >= 4))
    kept = np.flatnonzero(large)
    kept = kept[np.argsort(-sizes[kept], kind="stable")]
    remap = np.zeros(n_sections, dtype=np.int32)
    remap[kept] = np.arange(1, len(kept) + 1, dtype=np.int32)
    sections = remap[codes]

    tips = np.flatnonzero((forward ^ backward) & (sections != 0))
    outward = axes[tips] * np.where(backward[tips], 1, -1)[:, None]

    # Restore eligible walls around a unique section without connecting section IDs.
    sources = np.concatenate((*all_sources, *all_targets))
    targets = np.concatenate((*all_targets, *all_sources))
    unclaimed = np.iinfo(np.int32).max
    for _ in range(wall_steps):
        claimed = (sections[sources] > 0) & (sections[targets] == 0)
        owners = sections[sources[claimed]]
        addressed = targets[claimed]
        least = np.full(count, unclaimed, dtype=np.int32)
        greatest = np.zeros(count, dtype=np.int32)
        np.minimum.at(least, addressed, owners)
        np.maximum.at(greatest, addressed, owners)
        unique = least == greatest
        sections[unique] = greatest[unique]
    return sections, tips, outward.astype(np.float32)
