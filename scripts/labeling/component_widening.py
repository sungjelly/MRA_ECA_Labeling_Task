"""Widen segmented vessel components without joining neighboring vessels."""

from itertools import product

import numpy as np
from scipy import ndimage


WIDENING_FRACTION = 0.26
SLICE_NEIGHBORS = np.ones((3, 3), dtype=bool)
VOLUME_NEIGHBORS = np.ones((3, 3, 3), dtype=bool)


def _widen_slice(plane, widened):
    occupied = np.nonzero(plane)
    if not occupied[0].size:
        return np.empty((0, 2), dtype=np.intp)

    # Use dense local IDs for bounding boxes while retaining the original owners.
    owners, inverse = np.unique(plane[occupied], return_inverse=True)
    local_ids = np.zeros(plane.shape, dtype=np.int32)
    local_ids[occupied] = inverse + 1
    contested = np.zeros(plane.shape, dtype=bool)
    component_boxes = ndimage.find_objects(local_ids)
    for local_id, (owner, box) in enumerate(zip(owners, component_boxes, strict=True), 1):
        patches, _ = ndimage.label(local_ids[box] == local_id, structure=SLICE_NEIGHBORS)
        for patch_id, patch_box in enumerate(ndimage.find_objects(patches), 1):
            patch = patches[patch_box] == patch_id
            radius = np.sqrt(np.count_nonzero(patch) / np.pi)
            # Include a half voxel at the boundary, as in the original widening calibration.
            distance_limit = WIDENING_FRACTION * radius + 0.5
            padding = int(np.ceil(distance_limit))
            start = [outer.start + inner.start for outer, inner in zip(box, patch_box, strict=True)]
            stop = [outer.start + inner.stop for outer, inner in zip(box, patch_box, strict=True)]
            region = tuple(slice(max(0, lo - padding), min(size, hi + padding))
                           for lo, hi, size in zip(start, stop, plane.shape, strict=True))
            core = tuple(slice(lo - area.start, hi - area.start)
                         for lo, hi, area in zip(start, stop, region, strict=True))
            local_patch = np.zeros(plane[region].shape, dtype=bool)
            local_patch[core] = patch
            distance = ndimage.distance_transform_edt(~local_patch)
            eligible = (plane[region] == 0) & (distance <= distance_limit)
            claims = widened[region]
            contested[region] |= eligible & (claims != 0) & (claims != owner)
            claims[eligible & (claims == 0)] = owner

    widened[contested] = 0
    return np.argwhere((plane == 0) & (widened != 0))


def _new_contacts(widened, added, owners):
    """Find every addition touching a different component in the proposed volume."""
    blocked = np.zeros(len(added), dtype=bool)
    for offset in product((-1, 0, 1), repeat=3):
        if offset == (0, 0, 0):
            continue
        adjacent = added + offset
        inside = np.all((adjacent >= 0) & (adjacent < widened.shape), axis=1)
        neighbors = widened[tuple(adjacent[inside].T)]
        blocked[inside] |= (neighbors != 0) & (neighbors != owners[inside])
    return blocked


def _discard_detached(labels, widened, added, owners):
    for owner in np.unique(owners):
        points = added[owners == owner]
        start = np.maximum(points.min(axis=0) - 1, 0)
        stop = np.minimum(points.max(axis=0) + 2, labels.shape)
        box = tuple(slice(lo, hi) for lo, hi in zip(start, stop, strict=True))
        # A one-voxel margin contains any original seed touching these additions.
        connected = ndimage.binary_propagation(labels[box] == owner, structure=VOLUME_NEIGHBORS,
                                                mask=widened[box] == owner)
        detached = ~connected[tuple((points - start).T)]
        widened[tuple(points[detached].T)] = 0


def widen_components(labels: np.ndarray) -> np.ndarray:
    """Widen labeled components from their original axial cross sections.

    Each component has a positive ID and background has ID zero. Shared
    growth and additions that would connect distinct IDs are removed.
    """
    if labels.ndim != 3 or labels.dtype.kind not in "bui":
        raise ValueError("Expected a three-dimensional array of nonnegative component IDs.")
    if labels.dtype.kind == "i" and labels.min(initial=0) < 0:
        raise ValueError("Component IDs cannot be negative.")

    widened = labels.copy()
    added_by_slice = []
    for z, plane in enumerate(labels):
        added = _widen_slice(plane, widened[z])
        if len(added):
            added_by_slice.append(np.column_stack((np.full(len(added), z, dtype=np.intp), added)))
    if not added_by_slice:
        return widened

    added = np.concatenate(added_by_slice)
    owners = widened[tuple(added.T)]
    blocked = _new_contacts(widened, added, owners)
    widened[tuple(added[blocked].T)] = 0
    _discard_detached(labels, widened, added[~blocked], owners[~blocked])
    return widened
