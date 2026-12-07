"""Extend interior vessel branches using Hessian vesselness."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from scripts.segmentation.hessian_vesselness import SCALES, candidate_vesselness
from scripts.segmentation.vessel_centerlines import trace_centerlines
from scripts.segmentation.vessel_subcomponents import neighbor_edges


MAXIMUM_FORWARD_VOXELS = 15.0
TIP_RADIUS_VOXELS = 2.0
RADIUS_INCREASE_PER_VOXEL = 0.15
SOURCE_DEPTH_VOXELS = 4.5
CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)


@dataclass(frozen=True)
class TipSearch:
    group: int
    tip: np.ndarray
    box: tuple
    sources: np.ndarray
    candidates: np.ndarray


def _boundary_branches(paths, contact_points):
    """Assign original boundary voxels to the nearest centerline branches, including ties."""
    touched = np.zeros(len(paths), dtype=bool)
    if len(contact_points) and paths:
        centerline = cKDTree(np.concatenate(paths))
        branch_ids = np.repeat(np.arange(len(paths)), [len(path) for path in paths])
        distance, _ = centerline.query(contact_points)
        for nearest in centerline.query_ball_point(contact_points, np.nextafter(distance, np.inf)):
            touched[branch_ids[nearest]] = True
    return touched


def interior_tips(labels):
    """Yield open tips of branches that have no contact with either outer slice."""
    for group, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is None:
            continue
        mask = labels[box] == group
        origin = np.array([axis.start for axis in box])
        branches = trace_centerlines(np.pad(mask, 1))
        paths = [branch["points"] + origin - 1 for branch in branches]
        contacts = []
        for plane in sorted({0, labels.shape[0] - 1}):
            if box[0].start <= plane < box[0].stop:
                pixels = np.argwhere(mask[plane - origin[0]]) + origin[1:]
                contacts.extend((plane, y, x) for y, x in pixels)
        touched = _boundary_branches(paths, contacts)
        for branch, path, boundary_connected in zip(branches, paths, touched, strict=True):
            if boundary_connected or branch["closed"] or len(path) < 2:
                continue
            for body, junction in ((path, branch["start_junction"]), (path[::-1], branch["end_junction"])):
                if junction:
                    continue
                direction = body[0] - body[min(len(body) - 1, 4)]
                yield group, body[0], direction / np.linalg.norm(direction)


def _tip_search(labels, raw, group, tip, outward):
    """Prepare a widening corridor and its tip-connected seed voxels."""
    end = tip + MAXIMUM_FORWARD_VOXELS * outward
    radius = TIP_RADIUS_VOXELS + RADIUS_INCREASE_PER_VOXEL * MAXIMUM_FORWARD_VOXELS
    # Leave one extra voxel for the exclusion around other existing groups.
    margin = int(np.ceil(radius)) + 1
    low = np.maximum(np.floor(np.minimum(tip, end)).astype(int) - margin, 0)
    high = np.minimum(np.ceil(np.maximum(tip, end)).astype(int) + margin + 1, labels.shape)
    box = tuple(slice(start, stop) for start, stop in zip(low, high, strict=True))
    local = labels[box]
    offset = np.moveaxis(np.indices(local.shape, dtype=np.float32), 0, -1) + (low - tip)
    forward = offset @ outward
    lateral_squared = np.sum(offset**2, axis=-1) - forward**2
    width = TIP_RADIUS_VOXELS + RADIUS_INCREASE_PER_VOXEL * np.maximum(forward, 0.0)
    corridor = lateral_squared <= width**2

    intake = (local == group) & corridor & (forward >= -0.75) & (forward <= SOURCE_DEPTH_VOXELS)
    seed = np.zeros(local.shape, dtype=bool)
    seed[tuple(tip - low)] = True
    sources = ndimage.binary_propagation(seed, structure=CONNECTIVITY, mask=intake)
    foreign = (local != 0) & (local != group)
    blocked = ndimage.binary_dilation(foreign, structure=CONNECTIVITY)
    candidates = ((local == 0) & ~blocked & (raw[box] != 0) & corridor
                  & (forward >= 0.5) & (forward <= MAXIMUM_FORWARD_VOXELS))
    return TipSearch(group, tip, box, sources, candidates)


def grow_endpoints(labels, scores, searches, minimum_score, *, subcomponents=None):
    """Extend eligible tips in place and return the added-voxel mask."""
    proposals, proposed_groups, proposed_sections = [], [], []
    for search in searches:
        eligible = search.candidates & (scores[search.box] > minimum_score)
        reached = ndimage.binary_propagation(
            search.sources, structure=CONNECTIVITY, mask=search.sources | eligible,
        )
        origin = np.array([axis.start for axis in search.box])
        points = np.argwhere(reached & eligible) + origin
        if len(points):
            proposals.append(points)
            proposed_groups.append(np.full(len(points), search.group, dtype=labels.dtype))
            if subcomponents is not None:
                section = subcomponents[tuple(search.tip)]
                proposed_sections.append(np.full(len(points), section, dtype=subcomponents.dtype))

    added = np.zeros(labels.shape, dtype=bool)
    if not proposals:
        return added

    # Resolve overlapping and touching claims without giving one group priority.
    points, first, inverse = np.unique(
        np.concatenate(proposals), axis=0, return_index=True, return_inverse=True,
    )
    claims = np.concatenate(proposed_groups)
    owners = claims[first]
    sections = np.concatenate(proposed_sections)[first] if subcomponents is not None else None
    contested = np.zeros(len(points), dtype=bool)
    contested[inverse[claims != owners[inverse]]] = True
    available = np.flatnonzero(~contested)
    for starts, ends, _ in neighbor_edges(points[available], labels.shape):
        left, right = available[starts], available[ends]
        foreign = owners[left] != owners[right]
        contested[left[foreign]] = True
        contested[right[foreign]] = True

    for group in np.unique(owners[~contested]):
        indices = np.flatnonzero((owners == group) & ~contested)
        selected = points[indices]
        # Removing disputed voxels can sever a continuation. Drop any such pieces.
        low = selected.min(axis=0) - 1
        high = selected.max(axis=0) + 2
        low = np.maximum(low, 0)
        high = np.minimum(high, labels.shape)
        box = tuple(slice(start, stop) for start, stop in zip(low, high, strict=True))
        local_points = tuple((selected - low).T)
        sources = labels[box] == group
        allowed = sources.copy()
        allowed[local_points] = True
        connected = ndimage.binary_propagation(sources, structure=CONNECTIVITY, mask=allowed)[local_points]
        destinations = tuple(selected[connected].T)
        labels[destinations] = group
        if sections is not None:
            subcomponents[destinations] = sections[indices[connected]]
        added[destinations] = True
    return added


def extend_interior_branches(raw, labels, landmarks, raw_curvature_scale, *, minimum_score, subcomponents=None):
    """Rescore the tip corridors on the raw scan and extend the input masks in place."""
    before = int(np.count_nonzero(labels))
    searches = [_tip_search(labels, raw, *tip) for tip in interior_tips(labels)]
    print(f"  Endpoint growth: {len(searches)} interior-branch tips at Hessian > {minimum_score:.2f}", flush=True)
    candidates = np.zeros(raw.shape, dtype=bool)
    for search in searches:
        candidates[search.box] |= search.candidates
    scores = candidate_vesselness(raw, candidates, landmarks, raw_curvature_scale, scales=SCALES)
    added = grow_endpoints(labels, scores, searches, minimum_score, subcomponents=subcomponents)
    new_scores = scores[added]
    report = {
        "minimum_hessian_score_exclusive": minimum_score,
        "hessian_scales_slice_y_x": SCALES,
        "raw_curvature_scale": raw_curvature_scale,
        "maximum_forward_voxels": MAXIMUM_FORWARD_VOXELS,
        "tip_radius_voxels": TIP_RADIUS_VOXELS,
        "radius_increase_per_voxel": RADIUS_INCREASE_PER_VOXEL,
        "source_depth_voxels": SOURCE_DEPTH_VOXELS,
        "eligible_tips": [
            {"group": search.group, "coordinate_slice_y_x": search.tip.tolist()} for search in searches
        ],
        "hessian_candidate_voxels": int(candidates.sum()),
        "minimum_added_hessian_score": float(new_scores.min()) if len(new_scores) else None,
        "original_voxels": before,
        "added_voxels": len(new_scores),
        "final_voxels": before + len(new_scores),
    }
    return added, report
